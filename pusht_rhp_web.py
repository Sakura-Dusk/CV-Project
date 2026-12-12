"""通过浏览器操作原有 PushT 环境、接触预测器与推动执行器。"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import cv2
import numpy as np
import pygame

from pusht_rhp_adapter import (
    DryRunRHPBackend,
    PlanarFlowGeometryBackend,
    PushTContactEnv,
    RHP2DAdapter,
    ShortFlowPlanner,
    draw_overlay,
    load_official_rhp,
)
from pusht_rhp_visualize import ContactAwareExecutor, predict_short_flow
from pusht_contact_pipeline import BANK_BACKENDS, DEFAULT_BANK, make_adapter, configure_environment, executor_options


class Bridge:
    """HTTP 线程只交换输入和已编码图像；仿真全部留在主线程。"""

    def __init__(self, backend: str) -> None:
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.commands: deque[str] = deque()
        self.mouse = (256.0, 256.0)
        self.mouse_active = False
        self.jpeg: bytes | None = None
        self.last_frame = 0.0
        self.state = dict(
            ready=False, error=None, mode="loading", status="正在加载环境和模型",
            backend=backend, contacts=0, coverage=0.0, agent=None,
            steps=0, busy=False, last_result=None,
        )

    def update(self, **values) -> None:
        with self.lock:
            self.state.update(values)

    def input(self, message: dict) -> None:
        with self.lock:
            if "key" in message:
                key = message["key"]
                if key not in ("p", "e", "a", "r", "s", "escape"):
                    raise ValueError("未知按键")
                if key == "escape":
                    self.cancel.set()
                    # Drop stale prediction/push commands that may have arrived
                    # just before Esc. Reset/save remain safe to process later.
                    self.commands = deque(command for command in self.commands if command in ("r", "s"))
                elif not self.state["busy"] or key in ("r", "s"):
                    if len(self.commands) >= 8:
                        raise ValueError("待执行命令过多")
                    self.commands.append(key)
                self.mouse_active = False
            if "mouse" in message and not self.state["busy"]:
                point = message["mouse"]
                if not isinstance(point, list) or len(point) != 2:
                    raise ValueError("鼠标坐标必须是两个数")
                point = [float(value) for value in point]
                if not all(math.isfinite(value) for value in point):
                    raise ValueError("鼠标坐标必须有限")
                self.mouse = tuple(max(0.0, min(511.0, value)) for value in point)
                self.mouse_active = True
            if message.get("mouse_active") is False:
                self.mouse_active = False

    def take_commands(self) -> list[str]:
        with self.lock:
            result = list(self.commands)
            self.commands.clear()
            return result

    def target(self, holding: np.ndarray) -> np.ndarray:
        with self.lock:
            return np.asarray(self.mouse if self.mouse_active else holding, dtype=np.float32)

    def pause_mouse(self) -> None:
        with self.lock:
            self.mouse_active = False

    def capture(self, env: PushTContactEnv, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self.last_frame < 1 / 25:
            return
        self.last_frame = now
        rgb = pygame.surfarray.array3d(env.window).transpose(1, 0, 2)
        ok, encoded = cv2.imencode(
            ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88]
        )
        if ok:
            with self.lock:
                self.jpeg = encoded.tobytes()
                self.state.update(
                    ready=True, contacts=len(env.contact_events),
                    coverage=float(env._get_coverage()),
                    agent=list(env.agent.position), steps=len(env.action_history),
                )


def make_handler(bridge: Bridge):
    page = Path(__file__).with_suffix(".html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args) -> None:
            pass

        def send(self, code: int, content: bytes, mime: str) -> None:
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

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/":
                self.send(200, page, "text/html; charset=utf-8")
            elif path == "/frame.jpg":
                with bridge.lock:
                    jpeg = bridge.jpeg
                self.send(200 if jpeg else 503, jpeg or b"Loading", "image/jpeg")
            elif path == "/status":
                with bridge.lock:
                    content = json.dumps(bridge.state, ensure_ascii=False).encode()
                self.send(200, content, "application/json; charset=utf-8")
            else:
                self.send(404, b"Not found", "text/plain")

        def do_POST(self) -> None:
            if self.path != "/input":
                self.send(404, b"Not found", "text/plain")
                return
            # 浏览器只允许当前页面向本机仿真发送输入。
            origin = self.headers.get("Origin")
            if origin and origin != "http://" + self.headers.get("Host", ""):
                self.send(403, b"Origin rejected", "text/plain")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1024:
                    raise ValueError("请求长度无效")
                message = json.loads(self.rfile.read(length))
                if not isinstance(message, dict):
                    raise ValueError("请求必须是 JSON 对象")
                bridge.input(message)
            except (ValueError, TypeError, OverflowError) as error:
                self.send(400, str(error).encode(), "text/plain; charset=utf-8")
                return
            self.send(200, b'{"ok":true}', "application/json")

    return Handler


class CancelPush(Exception):
    pass


class BrowserExecutor(ContactAwareExecutor):
    def __init__(self, env: PushTContactEnv, bridge: Bridge) -> None:
        super().__init__(env)
        self.bridge = bridge

    def _draw(self, adapter_input, prediction) -> None:
        if self.bridge.cancel.is_set():
            raise CancelPush
        self.bridge.update(mode=self.state, status=self.status)
        super()._draw(adapter_input, prediction)
        self.bridge.capture(self.env)
        time.sleep(1 / self.env.control_hz)


def make_browser_executor(env, bridge, backend_name):
    if backend_name not in BANK_BACKENDS:
        return BrowserExecutor(env, bridge)
    from pusht_lookup_executor import BankPrimitiveExecutor

    def frame(adapter_input, prediction, executor):
        if bridge.cancel.is_set():
            raise CancelPush
        # 手动积分仍需捕获画面，但不能覆盖刚设置的预测／重置提示。
        if executor.state != "MANUAL":
            bridge.update(mode=executor.state, status=executor.status)
        env.render()
        draw_overlay(env, adapter_input, prediction, env.contact_events[-20:],
                     f"{backend_name} | {executor.state} | {executor.status}", transit_path=executor.last_transit_path)
        bridge.capture(env)
        time.sleep(0.03)

    return BankPrimitiveExecutor(env, frame_callback=frame, **executor_options(backend_name))


def run_simulation(args: argparse.Namespace, bridge: Bridge) -> None:
    adapter = make_adapter(args.backend, args.points, args.bank_dir, args.rhp_root)
    env = PushTContactEnv(obs_type="state", render_mode="human", damping=args.damping)
    env.control_hz, env.k_p, env.k_v = 30, 50.0, 14.0
    env.metadata = dict(env.metadata, render_fps=0)
    planner = ShortFlowPlanner(args.flow_step, np.deg2rad(args.flow_angle_deg))
    executor = None
    prediction = adapter_input = None
    remaining = 0
    try:
        env.reset(seed=args.seed)
        configure_environment(env, adapter, args.backend)
        executor = make_browser_executor(env, bridge, args.backend)
        bridge.update(mode="manual", status="移动鼠标控制小球；按 P 预测，再按 E 推动")
        while True:
            started = time.monotonic()
            pygame.event.pump()
            one_push = False
            if bridge.cancel.is_set():
                bridge.cancel.clear()
                remaining = 0
                bridge.pause_mouse()
                bridge.update(mode="manual", status="已停止算法，移动鼠标可接管", busy=False,
                              last_result={"stopped": True})
            for command in bridge.take_commands():
                if command == "r":
                    env.reset(seed=args.seed)
                    configure_environment(env, adapter, args.backend)
                    if args.backend in BANK_BACKENDS:
                        executor = make_browser_executor(env, bridge, args.backend)
                    else:
                        executor.reset()
                    bridge.pause_mouse()
                    prediction = adapter_input = None
                    remaining = 0
                    one_push = False
                    bridge.update(mode="manual", status="已重置到相同初态", last_result=None, busy=False)
                elif command == "s":
                    env.save_episode(args.save)
                    bridge.update(status=f"轨迹已保存：{args.save}")
                elif command == "p":
                    adapter_input, prediction, _ = predict_short_flow(env, adapter, planner)
                    bridge.update(mode="prediction", status="已显示接触预测，按 E 执行一次推动")
                elif command == "e":
                    if prediction is None:
                        bridge.update(status="请先按 P 生成接触预测")
                    else:
                        one_push = True
                elif command == "a":
                    remaining = args.max_replans

            episode_success = bool(getattr(executor, "first_hit_success", False)
                                   or env._get_coverage() > env.success_threshold)
            if (one_push or remaining) and episode_success:
                one_push = False
                remaining = 0
                bridge.update(mode="manual", status="已达到目标！按 R 重置", busy=False,
                              last_result={"task_success": True})
            elif one_push or remaining:
                bridge.pause_mouse()
                bridge.update(busy=True)
                try:
                    if args.backend in BANK_BACKENDS and not executor.prepare_for_observation():
                        remaining = 0
                        bridge.update(status=f"退离或等待失败：{executor.status}；请重新预测",
                                      last_result={"contact_confirmed": False, "failure": executor.status})
                        continue
                    if getattr(executor, "first_hit_success", False):
                        remaining = 0
                        bridge.update(status="推动过程中已达到目标！按 R 重置",
                                      last_result={"task_success": True})
                        continue
                    # P 只预览；E 也在真实退离后重新观察，避免执行手动移动前的旧 flow。
                    if remaining or args.backend in BANK_BACKENDS:
                        adapter_input, prediction, _ = predict_short_flow(env, adapter, planner)
                    if remaining:
                        remaining -= 1
                    confirmed = executor.execute(adapter_input, prediction)
                    if args.backend in BANK_BACKENDS:
                        confirmed = executor.last_result.get("first_contact_state") is not None
                    bridge.update(last_result={"contact_confirmed": bool(confirmed)}, status=(
                        "已确认实际接触" if confirmed else "本次未确认预测接触，请重置或重新预测"
                    ))
                    if getattr(executor, "last_result", {}).get("stopped"):
                        remaining = 0
                        bridge.update(status="当前选择保持不动；尚未达到目标，可重新预测",
                                      last_result={"contact_confirmed": False, "hold": True, "task_success": False})
                    if getattr(executor, "first_hit_success", False) or env._get_coverage() > env.success_threshold:
                        remaining = 0
                        bridge.update(status="已达到目标！按 R 重置",
                                      last_result={"contact_confirmed": bool(confirmed), "task_success": True})
                except CancelPush:
                    remaining = 0
                    bridge.cancel.clear()
                    bridge.update(status="已停止算法，移动鼠标可接管", last_result={"stopped": True})
                finally:
                    bridge.pause_mouse()
                    bridge.update(busy=bool(remaining), mode="auto" if remaining else "manual")
            elif not (args.backend in BANK_BACKENDS and episode_success):
                target = bridge.target(np.asarray(env.agent.position, dtype=np.float32))
                if args.backend in BANK_BACKENDS:
                    executor._adapter_input, executor._prediction = adapter_input, prediction
                    for _ in range(3):
                        executor._advance(target, "MANUAL")
                else:
                    env.step(target)

            env.render()
            draw_overlay(
                env, adapter_input, prediction, env.contact_events[-20:],
                f"{args.backend} | P predict | E push | A auto | R reset | S save",
                transit_path=executor.last_transit_path,
            )
            bridge.capture(env)
            time.sleep(max(0, 1 / env.control_hz - (time.monotonic() - started)))
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8873, help="本机 HTTP 端口，0 表示自动分配")
    parser.add_argument("--backend", choices=("rhp", "geometry", "dry-run", "lookup", "lookup-multiscale", "rhp-contact"), default="rhp")
    parser.add_argument("--bank-dir", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--rhp-root", type=Path, default=Path(__file__).resolve().parent / "third_party/Receding-Horizon-Pushing")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--points", type=int, default=64)
    parser.add_argument("--flow-step", type=float, default=30.0)
    parser.add_argument("--flow-angle-deg", type=float, default=10.0)
    parser.add_argument("--damping", type=float, default=0.0)
    parser.add_argument("--max-replans", type=int, default=30)
    parser.add_argument("--save", type=Path, default=Path("runs/web-episode.npz"))
    args = parser.parse_args()
    if args.max_replans < 1 or args.points < 3 or args.flow_step <= 0 or args.flow_angle_deg <= 0:
        parser.error("推动次数、flow 步长、角度必须大于零，采样点至少为 3")
    bridge = Bridge(args.backend)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(bridge))
    server.daemon_threads = True
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    print(f"PushT 交互地址：http://127.0.0.1:{server.server_port}", flush=True)
    try:
        run_simulation(args, bridge)
    except KeyboardInterrupt:
        pass
    except Exception as error:
        bridge.update(ready=False, busy=False, error=f"{type(error).__name__}: {error}")
        raise
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
