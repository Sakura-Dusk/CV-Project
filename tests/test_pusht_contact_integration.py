"""通过本机 HTTP 验证原浏览器入口的 lookup 预测、执行与 reset 后日志。"""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "data/flow_contact/pilot_t_v1"


@unittest.skipUnless((BANK / "manifest-bank.json").is_file(),
                     "需要已验收的固定T响应库，合成数据不替代集成验证")
class LookupWebIntegrationTests(unittest.TestCase):
    def test_original_web_lookup_execution_reset_and_save(self):
        with tempfile.TemporaryDirectory(prefix="pusht_lookup_web_test_") as temporary:
            directory = Path(temporary)
            configured_save = os.environ.get("PUSHT_WEB_SMOKE_SAVE")
            backend = os.environ.get("PUSHT_WEB_SMOKE_BACKEND", "lookup")
            save = Path(configured_save).resolve() if configured_save else directory / "episode.npz"
            self.assertFalse(save.exists(), "集成测试拒绝覆盖已有轨迹")
            log_path = directory / "server.log"
            with log_path.open("w") as log:
                process = subprocess.Popen(
                    [sys.executable, "pusht_rhp_web.py", "--backend", backend,
                     "--port", "0", "--seed", "0", "--max-replans", "2",
                     "--save", str(save)],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                    env={**os.environ, "SDL_VIDEODRIVER": "dummy",
                         "SDL_AUDIODRIVER": "dummy", "PYGAME_HIDE_SUPPORT_PROMPT": "1"},
                )
                base_url = None

                def ensure_running():
                    if process.poll() is not None:
                        self.fail("浏览器服务提前退出：\n" + log_path.read_text())

                def get_json():
                    ensure_running()
                    with urlopen(base_url + "/status", timeout=3) as response:
                        state = json.load(response)
                    self.assertIsNone(state.get("error"), state)
                    return state

                def wait_state(predicate, timeout=30):
                    deadline = time.monotonic() + timeout
                    latest = None
                    while time.monotonic() < deadline:
                        try:
                            latest = get_json()
                            if predicate(latest):
                                return latest
                        except (URLError, ConnectionError, TimeoutError):
                            ensure_running()
                        time.sleep(0.1)
                    self.fail(f"等待浏览器状态超时：{latest}\n{log_path.read_text()}")

                def post(key):
                    message = json.dumps({"key": key}).encode()
                    request = Request(base_url + "/input", data=message,
                                      headers={"Content-Type": "application/json",
                                               "Origin": base_url}, method="POST")
                    with urlopen(request, timeout=3) as response:
                        self.assertEqual(response.status, 200)
                        self.assertEqual(json.load(response), {"ok": True})

                try:
                    deadline = time.monotonic() + 20
                    while time.monotonic() < deadline:
                        ensure_running()
                        match = re.search(r"http://127\.0\.0\.1:(\d+)", log_path.read_text())
                        if match:
                            base_url = f"http://127.0.0.1:{match.group(1)}"
                            break
                        time.sleep(0.1)
                    self.assertIsNotNone(base_url, log_path.read_text())
                    initial = wait_state(lambda state: state.get("ready") is True)
                    self.assertEqual(initial["backend"], backend)
                    initial_coverage = initial["coverage"]
                    with urlopen(base_url + "/", timeout=3) as response:
                        self.assertEqual(response.status, 200)
                        self.assertIn("text/html", response.headers["Content-Type"])
                        self.assertGreater(len(response.read()), 1000)
                    with urlopen(base_url + "/frame.jpg", timeout=3) as response:
                        self.assertEqual(response.status, 200)
                        self.assertEqual(response.headers["Content-Type"], "image/jpeg")
                        self.assertTrue(response.read().startswith(b"\xff\xd8"))

                    post("p")
                    wait_state(lambda state: state.get("mode") == "prediction")
                    post("e")
                    completed = wait_state(
                        lambda state: state.get("last_result") is not None
                        and not state.get("busy"), timeout=90)
                    self.assertEqual(completed["last_result"], {"contact_confirmed": True})
                    self.assertGreater(completed["contacts"], 0)
                    self.assertGreater(completed["steps"], initial["steps"])
                    # 单次选点不保证最终覆盖率单调增加；这里只验实际推动发生。
                    self.assertTrue(np.isfinite(completed["coverage"]))
                    self.assertNotAlmostEqual(completed["coverage"], initial_coverage, places=5)

                    post("r")
                    reset = wait_state(lambda state: state.get("last_result") is None
                                       and "已重置" in state.get("status", ""))
                    self.assertAlmostEqual(reset["coverage"], initial_coverage, places=8)
                    self.assertEqual(reset["contacts"], 0)
                    post("p")
                    wait_state(lambda state: state.get("mode") == "prediction")
                    # reset 后再执行，才能发现 logger仍绑定旧space/工具shape的问题。
                    post("e")
                    repeated = wait_state(lambda state: state.get("last_result") is not None
                                          and not state.get("busy"), timeout=90)
                    self.assertEqual(repeated["last_result"], {"contact_confirmed": True})
                    self.assertGreater(repeated["contacts"], 0)
                    self.assertTrue(np.isfinite(repeated["coverage"]))
                    post("s")
                    deadline = time.monotonic() + 10
                    while time.monotonic() < deadline and not save.is_file():
                        get_json()
                        time.sleep(0.1)
                    self.assertTrue(save.is_file())
                    with np.load(save, allow_pickle=False) as episode:
                        self.assertGreater(len(episode["actions"]), 0)
                        self.assertEqual(len(episode["states"]), len(episode["actions"]) + 1)
                        self.assertGreater(len(episode["contacts"]), 0)
                        for name in episode.files:
                            self.assertTrue(np.isfinite(episode[name]).all(), name)
                    print(json.dumps({"web_lookup_smoke": "passed",
                                      "initial_coverage": initial_coverage,
                                      "executed_coverage": completed["coverage"],
                                      "reset_repeated_coverage": repeated["coverage"],
                                      "contact_records": repeated["contacts"],
                                      "saved_episode": str(save)}, ensure_ascii=False), flush=True)
                finally:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=10)


if __name__ == "__main__":
    unittest.main()
