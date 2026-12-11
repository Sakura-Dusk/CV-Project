"""PushAny 图形导入、预览、应用和手动推动浏览器入口。"""

from __future__ import annotations

import argparse
import base64
from collections import deque
import json
import math
import os
from pathlib import Path
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import cv2
import numpy as np

from flow_contact_pushany_import import ImportedShape, ShapeImportError, import_shape, save_imported_shape
from pushany_env import PushAnyContactEnv


MAX_UPLOAD_BYTES = 8 * 1024 * 1024
ALLOWED_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".svg"}


def _json_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


class PushAnyBridge:
    """HTTP 线程只交换轻量输入；Pymunk 环境始终由主线程操作。"""

    def __init__(self, output_dir: Path):
        self.lock = threading.Lock()
        self.commands: deque[str] = deque()
        self.mouse = np.array([100.0, 100.0], dtype=np.float64)
        self.mouse_active = False
        self.jpeg: bytes | None = None
        self.pending_import: ImportedShape | None = None
        self.output_dir = output_dir
        self.last_frame = 0.0
        self.state = {
            "ready": False, "error": None, "mode": "loading",
            "status": "正在加载 PushAny 环境", "shape_name": "",
            "pending_preview": None, "coverage": 0.0, "contacts": 0,
            "agent": None, "object_pose": None, "steps": 0,
            "saved_path": None,
        }

    def update(self, **values):
        with self.lock:
            self.state.update(values)

    def input(self, message: dict):
        with self.lock:
            if "key" in message:
                key = message["key"]
                if key not in ("apply", "r", "s", "escape"):
                    raise ValueError("未知按键")
                if len(self.commands) >= 8:
                    raise ValueError("待执行命令过多")
                self.commands.append(key)
                self.mouse_active = False
            if "mouse" in message:
                point = message["mouse"]
                if not isinstance(point, list) or len(point) != 2:
                    raise ValueError("鼠标坐标必须是二维数组")
                values = np.asarray(point, dtype=np.float64)
                if not np.isfinite(values).all():
                    raise ValueError("鼠标坐标必须有限")
                self.mouse = np.clip(values, -10000.0, 10000.0)
                self.mouse_active = True
            if message.get("mouse_active") is False:
                self.mouse_active = False

    def take_commands(self):
        with self.lock:
            commands = list(self.commands)
            self.commands.clear()
            return commands

    def target(self, fallback):
        with self.lock:
            return self.mouse.copy() if self.mouse_active else np.asarray(fallback, dtype=np.float64)

    def pause_mouse(self):
        with self.lock:
            self.mouse_active = False

    def set_pending(self, imported: ImportedShape, preview: dict):
        with self.lock:
            self.pending_import = imported
            self.state["pending_preview"] = preview

    def take_pending(self):
        with self.lock:
            imported = self.pending_import
            self.pending_import = None
            self.state["pending_preview"] = None
            return imported

    def capture(self, env: PushAnyContactEnv, force=False):
        now = time.monotonic()
        if not force and now - self.last_frame < 1 / 25:
            return
        self.last_frame = now
        rgb = env.render()
        ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            return
        with self.lock:
            self.jpeg = encoded.tobytes()
            self.state.update(
                ready=True, coverage=float(env.coverage()), contacts=len(env.contact_events),
                agent=np.asarray(env.agent.position, dtype=float).tolist(),
                object_pose=env.current_pose().tolist(), steps=len(env.action_history),
            )


def _check_origin(handler):
    origin = handler.headers.get("Origin")
    host = handler.headers.get("Host", "")
    return not origin or origin == "http://" + host


def _preview(imported: ImportedShape):
    asset = imported.asset
    source_name = imported.report.get("user_filename") if imported.report else None
    return {
        "source_format": imported.source_format,
        "name": Path(source_name).stem if source_name else (imported.source_path.stem if imported.source_path else "shape"),
        "holes": len(asset.rings) - 1,
        "boundary_points": int(len(asset.boundary_points_local)),
        "candidate_count": int(len(asset.points_local)),
        "valid_candidates": int(asset.geom_valid_mask.sum()),
        "sample_fit_ok": bool(asset.report["sample_fit_ok"]),
        "geometry_hash": asset.geometry_hash,
        "rings": [np.asarray(ring, dtype=float).round(5).tolist() for ring in asset.rings],
    }


def make_handler(bridge: PushAnyBridge, page: bytes):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def send(self, code: int, content: bytes, mime: str):
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            try:
                self.wfile.write(content)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def read_json(self, limit: int):
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > limit:
                raise ValueError("请求体大小无效")
            value = json.loads(self.rfile.read(length))
            if not isinstance(value, dict):
                raise ValueError("请求必须是 JSON 对象")
            return value

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/":
                self.send(200, page, "text/html; charset=utf-8")
            elif path == "/status":
                with bridge.lock:
                    payload = dict(bridge.state)
                self.send(200, _json_bytes(payload), "application/json; charset=utf-8")
            elif path == "/frame.jpg":
                with bridge.lock:
                    jpeg = bridge.jpeg
                self.send(200 if jpeg else 503, jpeg or b"Loading", "image/jpeg")
            else:
                self.send(404, b"Not found", "text/plain")

        def do_POST(self):
            if not _check_origin(self):
                self.send(403, b"Origin rejected", "text/plain")
                return
            try:
                if self.path == "/input":
                    bridge.input(self.read_json(4096))
                    self.send(200, b'{"ok":true}', "application/json")
                    return
                if self.path != "/import":
                    self.send(404, b"Not found", "text/plain")
                    return
                message = self.read_json(MAX_UPLOAD_BYTES * 4 // 3 + 8192)
                filename = Path(str(message.get("filename", ""))).name
                suffix = Path(filename).suffix.lower()
                if not filename or suffix not in ALLOWED_SUFFIXES:
                    raise ValueError("文件类型必须是 PNG/JPEG/BMP/TIFF/SVG")
                encoded = message.get("content_base64")
                if not isinstance(encoded, str) or len(encoded) > MAX_UPLOAD_BYTES * 4 // 3 + 64:
                    raise ValueError("上传内容无效或过大")
                try:
                    raw = base64.b64decode(encoded, validate=True)
                except Exception as error:
                    raise ValueError("content_base64 无效") from error
                if not raw or len(raw) > MAX_UPLOAD_BYTES:
                    raise ValueError("上传文件为空或超过 8MB")
                upload_dir = bridge.output_dir / "uploads"
                upload_dir.mkdir(parents=True, exist_ok=True)
                stored = upload_dir / f"{uuid.uuid4().hex}{suffix}"
                stored.write_bytes(raw)
                imported = import_shape(stored)
                imported.report["user_filename"] = filename
                preview = _preview(imported)
                bridge.set_pending(imported, preview)
                self.send(200, _json_bytes({"ok": True, "preview": preview}), "application/json")
                return
            except (ValueError, ShapeImportError, OSError) as error:
                self.send(422, _json_bytes({"ok": False, "error": str(error)}),
                          "application/json; charset=utf-8")

    return Handler


def _make_env(asset: ImportedShape | Any, args):
    shape_asset = asset.asset if isinstance(asset, ImportedShape) else asset
    return PushAnyContactEnv(
        shape_asset, obs_type="state", render_mode="rgb_array",
        object_pose=[256.0, 256.0, 0.0], tool_pose=[100.0, 100.0, 0.0],
        goal_pose=[286.0, 256.0, 0.0], world_size=args.world_size,
    )


def run_simulation(args, bridge: PushAnyBridge):
    initial = import_shape(args.shape)
    env = _make_env(initial, args)
    current_import = initial
    try:
        env.reset(seed=args.seed)
        bridge.update(mode="manual", shape_name=args.shape.stem, status="已加载默认图形；导入新图形后点击应用")
        bridge.capture(env, force=True)
        while True:
            for command in bridge.take_commands():
                if command == "apply":
                    imported = bridge.take_pending()
                    if imported is None:
                        bridge.update(status="还没有待应用的图形")
                        continue
                    old_env = env
                    env = _make_env(imported, args)
                    env.reset(seed=args.seed)
                    old_env.close()
                    current_import = imported
                    asset_dir = args.output / "assets" / f"{imported.source_path.stem}-{imported.asset.geometry_hash[:10]}"
                    try:
                        save_imported_shape(imported, asset_dir)
                    except FileExistsError:
                        pass
                    bridge.pause_mouse()
                    user_name = imported.report.get("user_filename") if imported.report else None
                    bridge.update(mode="manual", shape_name=Path(user_name).stem if user_name else imported.source_path.stem,
                                  status="图形已应用；移动画布中的工具开始推动",
                                  saved_path=str(asset_dir))
                elif command == "r":
                    env.reset(seed=args.seed)
                    bridge.pause_mouse()
                    bridge.update(mode="manual", status="已重置当前图形", saved_path=None)
                elif command == "s":
                    args.output.mkdir(parents=True, exist_ok=True)
                    path = args.output / f"episode-{int(time.time() * 1000)}.npz"
                    env.save_episode(path)
                    bridge.update(status=f"轨迹已保存：{path}", saved_path=str(path))
                elif command == "escape":
                    bridge.pause_mouse()
                    bridge.update(status="已停止当前随动；移动鼠标可以继续手动推动")

            target = bridge.target(env.agent.position)
            with bridge.lock:
                active = bool(bridge.mouse_active)
            if active:
                env.step(target)
            bridge.capture(env)
            time.sleep(0.03)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8875)
    parser.add_argument("--shape", type=Path,
                        default=Path("examples/pushany_inputs/ring.svg"))
    parser.add_argument("--output", type=Path, default=Path("runs/pushany-web-v1"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--world-size", type=float, default=512.0)
    args = parser.parse_args()
    if args.port < 0 or args.port > 65535 or args.world_size <= 0:
        parser.error("port/world-size 参数无效")
    args.output.mkdir(parents=True, exist_ok=True)
    page = Path(__file__).with_name("pushany_web.html").read_bytes()
    bridge = PushAnyBridge(args.output)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(bridge, page))
    server.daemon_threads = True
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    print(f"PushAny 交互地址：http://127.0.0.1:{server.server_port}", flush=True)
    try:
        run_simulation(args, bridge)
    except KeyboardInterrupt:
        pass
    except Exception as error:
        bridge.update(ready=False, error=f"{type(error).__name__}: {error}")
        raise
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
