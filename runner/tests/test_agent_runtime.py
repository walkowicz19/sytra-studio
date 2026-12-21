import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from sytra_runner.agent_runtime import AgentRuntime, Computers, quick_actions, request_json
from sytra_runner.desktop_control import Desktop, Frame


def test_desktop_batch_is_bounded_and_rejects_stale_observation():
    current = [Frame(4, 4, 4, 4, bytes([0] * 48))]
    executed = []
    desktop = Desktop(lambda: current[0], lambda action, frame: executed.append(action))
    frame = desktop.observe()
    assert frame["image_url"].startswith("data:image/")
    assert quick_actions("role para baixo", frame) == [{"type": "scroll", "amount": -3, "x": 2, "y": 2}]
    assert quick_actions("open browser", frame) is None
    result = desktop.act(frame["frame_id"], [{"type": "click", "x": 2, "y": 1},
                                                {"type": "type", "text": "hello"},
                                                {"type": "key", "key": "enter"}])
    assert result["executed"] == 3
    with pytest.raises(ValueError, match="expired"):
        desktop.act("old-frame", [{"type": "key", "key": "enter"}])
    current[0] = Frame(4, 4, 4, 4, bytes([255] * 48))
    with pytest.raises(ValueError, match="Target changed"):
        desktop.act(result["frame_id"], [{"type": "click", "x": 0, "y": 0}])
    assert len(executed) == 3


def test_host_ask_mode_is_never_executed_unattended(tmp_path):
    broker = Computers(tmp_path)
    with pytest.raises(PermissionError):
        broker.execute({"id": "agent", "computer_mode": "pc_ask"}, "computer_observe", {}, lambda: False)


def test_durable_routine_claim_executes_tools_and_survives_restart(tmp_path):
    calls = []
    class ModelHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args): pass
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(payload)
            if len(calls) == 1:
                message = {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "write-1", "type": "function", "function": {"name": "workspace_write",
                        "arguments": json.dumps({"path": "result.txt", "content": "agent result"})}}]}
            else:
                message = {"role": "assistant", "content": "Routine completed."}
            body = json.dumps({"choices": [{"message": message}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    server = ThreadingHTTPServer(("127.0.0.1", 0), ModelHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    agents = tmp_path / "agents"
    agents.mkdir()
    (agents / "registry.json").write_text(json.dumps([{
        "id": "alpha", "name": "Alpha", "computer_mode": "sandbox", "model_id": "fixture",
        "endpoint_url": f"http://127.0.0.1:{server.server_port}", "routine_enabled": True,
        "routine_interval_mins": 30, "routine_prompt": "Write the result.",
    }]), encoding="utf-8")
    runtime = AgentRuntime(tmp_path)
    try:
        runtime.tick()
        deadline = time.monotonic() + 8
        while runtime.status()["jobs"]["alpha"]["status"] in ("queued", "running") and time.monotonic() < deadline:
            time.sleep(.02)
        job = runtime.status()["jobs"]["alpha"]
        assert job["status"] == "completed", job
        assert job["summary"] == "Routine completed."
        assert (agents / "alpha" / "workspace" / "result.txt").read_text() == "agent result"
        assert len(calls) == 2
        restarted = AgentRuntime(tmp_path)
        restarted.tick()
        assert len(calls) == 2
        assert restarted.status()["jobs"]["alpha"]["history"][0]["status"] == "completed"
        with pytest.raises(ValueError):
            restarted._workspace_path("alpha", "../registry.json")
        restarted.set_enabled(False)
        assert not restarted.status()["enabled"]
        restarted.pool.shutdown(wait=True)
    finally:
        runtime.pool.shutdown(wait=True)
        server.shutdown()
        server.server_close()


def test_standalone_scheduler_executes_without_a_chat_client_and_recovers(tmp_path):
    calls = []

    class ModelHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            calls.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps({"choices": [{"message": {"role": "assistant", "content": "Background result"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), ModelHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    directory = tmp_path / "agents" / "runtime"
    directory.mkdir(parents=True)
    (directory.parent / "registry.json").write_text(json.dumps([{
        "id": "standalone", "name": "Standalone", "computer_mode": "sandbox", "model_id": "fixture",
        "endpoint_url": f"http://127.0.0.1:{server.server_port}", "routine_enabled": True,
        "routine_interval_mins": 30, "routine_prompt": "Report status.",
    }]), encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    processes = []

    def start():
        process = subprocess.Popen([sys.executable, "-m", "sytra_runner.agent_runtime", "--workspace", str(tmp_path)],
                                   env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        processes.append(process)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                endpoint = json.loads((directory / "endpoint.json").read_text())
                if endpoint["pid"] == process.pid:
                    return process, endpoint
            except (OSError, ValueError):
                pass
            time.sleep(.05)
        pytest.fail("Standalone agent process failed to start")

    try:
        process, endpoint = start()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            state = json.loads((directory / "state.json").read_text())
            if state["jobs"].get("standalone", {}).get("status") == "completed":
                break
            time.sleep(.05)
        assert state["jobs"]["standalone"]["summary"] == "Background result"
        process.terminate()
        process.wait(timeout=5)
        _, restarted = start()
        status = request_json(f'http://127.0.0.1:{restarted["port"]}/status', {}, restarted["token"], 2)
        assert status["jobs"]["standalone"]["status"] == "completed"
        time.sleep(.2)
        assert len(calls) == 1
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=5)
        server.shutdown()
        server.server_close()
