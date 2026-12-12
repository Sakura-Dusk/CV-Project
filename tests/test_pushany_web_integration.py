"""PushAny 浏览器入口的上传、应用、手动推动、重置和保存集成测试。"""

import base64
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]


class PushAnyWebIntegrationTests(unittest.TestCase):
    def test_upload_preview_apply_manual_reset_and_save(self):
        with tempfile.TemporaryDirectory(prefix="pushany_web_test_") as tmp:
            output = Path(tmp) / "output"
            log_path = Path(tmp) / "server.log"
            with log_path.open("w") as log:
                process = subprocess.Popen(
                    [sys.executable, "pushany_web.py", "--port", "0",
                     "--shape", "examples/pushany_inputs/ring.svg",
                     "--output", str(output)],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                    env={**os.environ, "SDL_VIDEODRIVER": "dummy",
                         "SDL_AUDIODRIVER": "dummy", "PYGAME_HIDE_SUPPORT_PROMPT": "1"},
                )
                try:
                    base = self._wait_for_url(process, log_path)

                    def status():
                        self._ensure_running(process, log_path)
                        with urlopen(base + "/status", timeout=3) as response:
                            return json.load(response)

                    initial = self._wait_until(status, lambda value: value["ready"])
                    self.assertEqual(initial["shape_name"], "ring")
                    with urlopen(base + "/", timeout=3) as response:
                        page = response.read().decode()
                    self.assertIn("导入图形", page)
                    with urlopen(base + "/frame.jpg", timeout=3) as response:
                        self.assertEqual(response.headers["Content-Type"], "image/jpeg")
                        self.assertTrue(response.read().startswith(b"\xff\xd8"))

                    invalid = self._post(base + "/import", {"filename": "bad.txt", "content_base64": "eA=="})
                    self.assertEqual(invalid[0], 422)
                    self.assertIn("文件类型", invalid[1]["error"])

                    svg = b'''<svg xmlns="http://www.w3.org/2000/svg"><path d="M0 0 L100 0 L100 30 L30 30 L30 100 L0 100 Z"/></svg>'''
                    code, imported = self._post(base + "/import", {
                        "filename": "concave-upload.svg",
                        "content_base64": base64.b64encode(svg).decode(),
                    })
                    self.assertEqual(code, 200)
                    self.assertEqual(imported["preview"]["name"], "concave-upload")
                    self.assertEqual(imported["preview"]["candidate_count"], 256)
                    pending = self._wait_until(status, lambda value: value["pending_preview"] is not None)
                    self.assertEqual(pending["pending_preview"]["name"], "concave-upload")

                    code, applied = self._post(base + "/input", {"key": "apply"})
                    self.assertEqual(code, 200)
                    self.assertTrue(applied["ok"])
                    changed = self._wait_until(status, lambda value: value["shape_name"] == "concave-upload"
                                               and value["pending_preview"] is None)
                    self.assertEqual(changed["steps"], 0)
                    self.assertTrue((output / "assets").exists())

                    self._post(base + "/input", {"mouse": [180, 220]})
                    moved = self._wait_until(status, lambda value: value["steps"] > 0)
                    self.assertGreater(moved["steps"], 0)
                    self.assertIsNone(moved["error"])

                    self._post(base + "/input", {"key": "s"})
                    saved = self._wait_until(status, lambda value: isinstance(value["saved_path"], str)
                                             and value["saved_path"].endswith(".npz"))
                    self.assertTrue(Path(saved["saved_path"]).is_file())

                    self._post(base + "/input", {"key": "r"})
                    reset = self._wait_until(status, lambda value: value["steps"] == 0 and value["contacts"] == 0)
                    self.assertEqual(reset["shape_name"], "concave-upload")
                    self.assertIsNone(reset["error"])
                finally:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill(); process.wait(timeout=10)

    @staticmethod
    def _ensure_running(process, log_path):
        if process.poll() is not None:
            raise AssertionError("PushAny web 提前退出：\n" + log_path.read_text())

    def _wait_for_url(self, process, log_path):
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            self._ensure_running(process, log_path)
            match = re.search(r"http://127\.0\.0\.1:(\d+)", log_path.read_text())
            if match:
                return f"http://127.0.0.1:{match.group(1)}"
            time.sleep(.05)
        self.fail("PushAny web 启动超时：\n" + log_path.read_text())

    def _wait_until(self, function, predicate, timeout=15):
        deadline = time.monotonic() + timeout
        latest = None
        while time.monotonic() < deadline:
            latest = function()
            if predicate(latest):
                return latest
            time.sleep(.1)
        self.fail(f"PushAny web 状态等待超时：{latest}")

    @staticmethod
    def _post(url, payload):
        request = Request(url, data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json", "Origin": url.split("/", 3)[0] + "//" + url.split("/", 3)[2]},
                          method="POST")
        try:
            with urlopen(request, timeout=5) as response:
                return response.status, json.load(response)
        except HTTPError as error:
            return error.code, json.load(error)


if __name__ == "__main__":
    unittest.main()
