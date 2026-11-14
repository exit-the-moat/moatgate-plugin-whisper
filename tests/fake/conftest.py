"""Start the plugin's fake runner as Drawbridge would (no cards) and stop it with the graceful-stop request."""

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture
def runner(tmp_path):
    port = _port()
    env = {**os.environ, "DRAWBRIDGE_SOCKET": f"tcp:127.0.0.1:{port}", "DRAWBRIDGE_FAKE": "1",
           "DRAWBRIDGE_FAKE_SPEED": "0.01", "DRAWBRIDGE_CACHE_DIR": str(tmp_path / "cache"),
           "PYTHONPATH": str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    import yaml
    m = yaml.safe_load((ROOT / "drawbridge.yaml").read_text())
    entry = [sys.executable if x in ("python", "python3") else x for x in m["runtime"]["fake_entry"]]
    p = subprocess.Popen(entry, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    base = f"http://127.0.0.1:{port}"
    for _ in range(300):
        try:
            if httpx.get(base + "/ready", timeout=1).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        time.sleep(0.05)
    else:
        p.kill()
        raise AssertionError(p.stdout.read())
    yield base, m
    httpx.post(base + "/shutdown", timeout=5)
    out, _ = p.communicate(timeout=30)
    import re
    assert re.search(m["runtime"]["close_marker"], out), out[-2000:]
