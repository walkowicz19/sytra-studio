"""Persistent, local agent scheduler and computer broker.

Inspired by OpenBot's per-agent computers and Freefall's observe/act loop:
the planner gets a fresh image, executes a small batch, then gets feedback.
The scheduler owns claims and results independently of the chat window.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import re
import secrets
import subprocess
import threading
import time
import urllib.parse
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .desktop_control import Desktop
from .subprocess_utils import silent_subprocess_kwargs
from .web_search import search_web

MAX_REPLY = 12 * 1024 * 1024
ID = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
IMAGE = "sytra-agent-desktop:1.3.1"
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None

NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


def read_json(path, fallback):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return fallback


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + secrets.token_hex(6) + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def request_json(url, data=None, token=None, timeout=60):
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, headers=headers,
                                     data=None if data is None else json.dumps(data).encode())
    with NO_PROXY.open(request, timeout=timeout) as response:
        body = response.read(MAX_REPLY + 1)
    if len(body) > MAX_REPLY:
        raise RuntimeError("Response exceeds the agent runtime limit.")
    return json.loads(body)


def function_tool(name, description, properties=None, required=None):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties or {},
                           "required": required or []}}}


DESKTOP_TOOLS = [
    function_tool("computer_observe", "Observe the latest desktop screenshot and frame ID. Coordinates use screenshot pixels."),
    function_tool("computer_act", "Execute up to eight bounded actions against the observed frame. The result includes a fresh screenshot. Use type=click,double_click,scroll,type,key,wait. For click/scroll give x,y, for scroll give amount, for type give text, for key give key, for wait give ms.",
                  {"frame_id": {"type": "string"}, "actions": {"type": "array", "items": {"type": "object"}}},
                  ["frame_id", "actions"]),
]
WORKSPACE_TOOLS = [
    function_tool("workspace_list", "List files within the agent's workspace.", {"path": {"type": "string"}}),
    function_tool("workspace_read", "Read a text file within the agent's workspace.", {"path": {"type": "string"}}, ["path"]),
    function_tool("workspace_write", "Write a bounded text file within the agent's workspace.",
                  {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
    function_tool("web_search", "Search public web information.", {"query": {"type": "string"}}, ["query"]),
]


def quick_actions(text, frame):
    """Exact common commands skip model inference; ambiguity goes to the planner."""
    value = text.strip()
    lower = value.casefold()
    center = {"x": frame["width"] // 2, "y": frame["height"] // 2}
    if lower in ("scroll down", "rolar para baixo", "role para baixo"):
        return [{"type": "scroll", "amount": -3, **center}]
    if lower in ("scroll up", "rolar para cima", "role para cima"):
        return [{"type": "scroll", "amount": 3, **center}]
    match = re.fullmatch(r"(?:click|clique)\s+(\d+)\s*[, ]\s*(\d+)", lower)
    if match:
        return [{"type": "click", "x": int(match[1]), "y": int(match[2])}]
    match = re.fullmatch(r"(?:press|pressione)\s+([a-z0-9+]+)", lower)
    if match:
        return [{"type": "key", "key": match[1]}]
    match = re.fullmatch(r"(?:type|digite)\s+(.+)", value, re.IGNORECASE)
    if match:
        return [{"type": "type", "text": match[1]}]
    return None


class Computers:
    def __init__(self, workspace):
        self.workspace = workspace
        self.host = Desktop()
        self.host_lock = threading.Lock()
        self.host_owner = None
        self.containers = {}
        self.lock = threading.Lock()

    def docker(self, *args, timeout=300):
        result = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout,
                                **silent_subprocess_kwargs())
        if result.returncode:
            raise RuntimeError((result.stderr or result.stdout or "Docker command failed")[-2000:])
        return result.stdout.strip()

    def dedicated(self, agent_id):
        # Names include the workspace hash, so identical agent IDs in different
        # installations never share a computer or persistent volume.
        identity = hashlib.sha256(f"{self.workspace}:{agent_id}".encode()).hexdigest()[:20]
        name = "sytra-agent-" + identity
        with self.lock:
            cached = self.containers.get(agent_id)
            if cached:
                try:
                    request_json(cached[0] + "/health", {}, cached[1], 1)
                    return cached
                except Exception:
                    self.containers.pop(agent_id, None)
            try:
                info = json.loads(self.docker("inspect", name, timeout=15))[0]
                if info.get("Config", {}).get("Labels", {}).get("sytra.computer") != identity:
                    raise PermissionError("Container name belongs to another application.")
                token = next(item.split("=", 1)[1] for item in info["Config"]["Env"]
                             if item.startswith("SYTRA_DESKTOP_TOKEN="))
                if not info["State"]["Running"]:
                    self.docker("start", name, timeout=60)
            except (RuntimeError, IndexError):
                try:
                    self.docker("image", "inspect", IMAGE, timeout=15)
                except RuntimeError:
                    source = self.workspace / "runner" / "sytra_runner"
                    self.docker("build", "-f", str(source / "desktop.Dockerfile"),
                                "-t", IMAGE, str(source), timeout=900)
                token = secrets.token_urlsafe(32)
                root = self.workspace / "agents" / agent_id / "workspace"
                root.mkdir(parents=True, exist_ok=True)
                if not root.resolve().is_relative_to((self.workspace / "agents").resolve()):
                    raise ValueError("Agent workspace escapes the agents directory.")
                self.docker("run", "-d", "--name", name, "--memory", "2g", "--cpus", "2",
                            "--pids-limit", "512", "--cap-drop", "ALL",
                            "--security-opt", "no-new-privileges", "--shm-size", "256m",
                            "--label", f"sytra.computer={identity}",
                            "-p", "127.0.0.1::8765",
                            "-e", f"SYTRA_DESKTOP_TOKEN={token}",
                            "--mount", f"type=bind,source={root.resolve()},target=/workspace",
                            "--mount", f"type=volume,source={name}-home,target=/home/sytra",
                            IMAGE, timeout=120)
            port = self.docker("port", name, "8765/tcp", timeout=15).splitlines()[0].rsplit(":", 1)[1]
            endpoint = f"http://127.0.0.1:{int(port)}"
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                try:
                    request_json(endpoint + "/health", {}, token, 1)
                    self.containers[agent_id] = (endpoint, token)
                    return endpoint, token
                except Exception:
                    time.sleep(0.25)
            raise RuntimeError("Dedicated desktop did not become ready.")

    def stop(self, agent_id):
        identity = hashlib.sha256(f"{self.workspace}:{agent_id}".encode()).hexdigest()[:20]
        name = "sytra-agent-" + identity
        with self.lock:
            self.containers.pop(agent_id, None)
            try:
                info = json.loads(self.docker("inspect", name, timeout=15))[0]
            except RuntimeError:
                return
            if info.get("Config", {}).get("Labels", {}).get("sytra.computer") != identity:
                raise PermissionError("Container name belongs to another application.")
            self.docker("stop", "-t", "3", name, timeout=15)

    def execute(self, agent, tool, args, cancelled, interactive=False):
        mode, agent_id = agent.get("computer_mode", "sandbox"), agent["id"]
        if cancelled():
            raise RuntimeError("Agent run cancelled.")
        if mode == "dedicated":
            endpoint, token = self.dedicated(agent_id)
            observe = lambda: request_json(endpoint + "/observe", {}, token, 15)
            act = lambda frame, actions: request_json(endpoint + "/act", {"frame_id": frame, "actions": actions}, token, 15)
            return self._operation(tool, args, observe, act, cancelled)
        if mode not in ("pc_ask", "pc_auto") or (mode == "pc_ask" and not interactive):
            raise PermissionError("This agent has no unattended host-desktop permission.")
        with self.host_lock:
            def observe():
                self.host_owner = agent_id
                return self.host.observe()
            def act(frame, actions):
                if self.host_owner != agent_id:
                    raise ValueError("Host desktop ownership changed; observe again.")
                return self.host.act(frame, actions, cancelled)
            return self._operation(tool, args, observe, act, cancelled)

    @staticmethod
    def _operation(tool, args, observe, act, cancelled):
        if tool == "computer_observe":
            return observe()
        if tool == "computer_quick":
            frame = observe()
            actions = quick_actions(args.get("text", ""), frame)
            if not actions:
                return {"handled": False}
            if cancelled():
                raise RuntimeError("Agent run cancelled.")
            return {"handled": True, **act(frame["frame_id"], actions)}
        if tool == "computer_act":
            if cancelled():
                raise RuntimeError("Agent run cancelled.")
            return act(args["frame_id"], args["actions"])
        raise ValueError("Unknown desktop tool")


class AgentRuntime:
    def __init__(self, workspace):
        self.workspace = Path(workspace).resolve()
        self.directory = self.workspace / "agents" / "runtime"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.state_path = self.directory / "state.json"
        self.state = read_json(self.state_path, {"enabled": True, "jobs": {}})
        if not isinstance(self.state, dict):
            self.state = {"enabled": True, "jobs": {}}
        self.state.setdefault("jobs", {})
        self.lock = threading.RLock()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sytra-agent")
        self.running = {}
        self.computer_cancel = {}
        self.computers = Computers(self.workspace)
        for job in self.state["jobs"].values():
            if job.get("status") in ("running", "queued"):
                job.update(status="interrupted", finished_at=int(time.time()))
        self.persist()

    def persist(self):
        atomic_json(self.state_path, self.state)

    def agents(self):
        registry = read_json(self.workspace / "agents" / "registry.json", [])
        return {a["id"]: a for a in registry if isinstance(a, dict) and ID.fullmatch(str(a.get("id", "")))}

    def agent(self, agent_id):
        agent = self.agents().get(agent_id)
        if not agent:
            raise ValueError("Select a registered agent first.")
        return agent

    def status(self):
        with self.lock:
            agents = self.agents()
            return {"available": True, "enabled": self.state.get("enabled", True),
                    "jobs": {k: v for k, v in self.state["jobs"].items() if k in agents}}

    def set_enabled(self, enabled):
        with self.lock:
            self.state["enabled"] = bool(enabled)
            if not enabled:
                for event in self.running.values():
                    event.set()
            self.persist()
        return self.status()

    def cancel(self, agent_id):
        with self.lock:
            for events in (self.running, self.computer_cancel):
                if agent_id in events:
                    events[agent_id].set()
        return {"ok": True}

    def stop_computer(self, agent_id):
        if not ID.fullmatch(str(agent_id)):
            raise ValueError("Invalid agent identifier.")
        self.cancel(agent_id)
        agent = self.agents().get(agent_id)
        if agent is None or agent.get("computer_mode") == "dedicated" or agent_id in self.computers.containers:
            self.computers.stop(agent_id)
        return {"ok": True}

    def claim(self, agent_id, manual=False):
        agent = self.agent(agent_id)
        if not agent.get("routine_prompt", "").strip():
            raise ValueError("Set a routine instruction first.")
        with self.lock:
            if agent_id in self.running:
                return self.status()
            if not manual and (not self.state.get("enabled", True) or not agent.get("routine_enabled")):
                return self.status()
            event = threading.Event()
            self.running[agent_id] = event
            previous = self.state["jobs"].get(agent_id, {})
            self.state["jobs"][agent_id] = {**previous, "status": "queued", "started_at": int(time.time()),
                                             "run_id": secrets.token_hex(12), "error": None}
            self.persist()
            self.pool.submit(self.run, agent_id, event)
            return self.status()

    def tick(self):
        with self.lock:
            if not self.state.get("enabled", True) or self.running:
                return
            now = int(time.time())
            for agent_id, agent in self.agents().items():
                if not agent.get("routine_enabled") or not agent.get("routine_prompt", "").strip():
                    continue
                job = self.state["jobs"].get(agent_id, {})
                last = job.get("finished_at") or job.get("started_at") or agent.get("last_routine_at") or 0
                interval = max(1, min(1440, int(agent.get("routine_interval_mins") or 30))) * 60
                if now - last >= interval:
                    self.claim(agent_id)
                    break

    def _workspace_path(self, agent_id, path):
        root = self.workspace / "agents" / agent_id / "workspace"
        root.mkdir(parents=True, exist_ok=True)
        root = root.resolve()
        if not root.is_relative_to((self.workspace / "agents").resolve()):
            raise ValueError("Invalid agent workspace.")
        requested = Path(path)
        if requested.is_absolute() or ".." in requested.parts:
            raise ValueError("Path escapes agent workspace.")
        target = (root / requested).resolve()
        if not target.is_relative_to(root):
            raise ValueError("Path escapes agent workspace.")
        return target

    def tool(self, agent, name, args, event):
        if event.is_set():
            raise RuntimeError("Routine cancelled.")
        if name.startswith("computer_"):
            return self.computers.execute(self.agent(agent["id"]), name, args, event.is_set)
        if name == "web_search":
            return search_web(str(args["query"]))
        target = self._workspace_path(agent["id"], str(args.get("path", "")))
        if name == "workspace_list":
            return {"entries": [{"name": p.name, "is_dir": p.is_dir()} for p in sorted(target.iterdir())[:200]]}
        if name == "workspace_read":
            with target.open("rb") as handle:
                return {"content": handle.read(65536).decode(errors="replace")}
        if name == "workspace_write":
            content = str(args["content"]).encode()
            if len(content) > 256 * 1024:
                raise ValueError("File exceeds the workspace limit.")
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_name(target.name + "." + secrets.token_hex(6) + ".tmp")
            temp.write_bytes(content)
            os.replace(temp, target)
            return {"written": str(args["path"]), "bytes": len(content)}
        raise ValueError("Unsupported agent tool.")

    @staticmethod
    def endpoint(agent):
        defaults = {"ollama": "http://127.0.0.1:11434", "lmstudio": "http://127.0.0.1:1234"}
        base = (agent.get("endpoint_url") or defaults.get(agent.get("provider"), "http://127.0.0.1:8080")).rstrip("/")
        url = urllib.parse.urlsplit(base)
        if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("Configure a valid OpenAI-compatible endpoint for the agent.")
        if base.endswith("/v1"):
            base = base[:-3]
        return base, url.hostname in ("127.0.0.1", "localhost", "::1")

    def plan(self, agent, event):
        if event.is_set():
            raise RuntimeError("Routine cancelled.")
        base, local = self.endpoint(agent)
        model = agent.get("model_id")
        if not model:
            models = request_json(base + "/v1/models", timeout=15).get("data", [])
            if not models:
                raise RuntimeError("The agent's model server is unavailable or has no loaded model.")
            model = models[0]["id"]
        mode = agent.get("computer_mode", "sandbox")
        tools = WORKSPACE_TOOLS + (DESKTOP_TOOLS if mode == "dedicated" or (mode == "pc_auto" and local) else [])
        names = {tool["function"]["name"] for tool in tools}
        skills = []
        roots = {"workspace": self.workspace / ".agents" / "skills",
                 "user": Path.home() / ".sytra" / "skills",
                 "user-agents": Path.home() / ".agents" / "skills",
                 "user-codex": Path.home() / ".codex" / "skills"}
        for skill in agent.get("skill_ids", [])[:8]:
            scope, _, name = str(skill).partition(":")
            if scope in roots and re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", name):
                root = roots[scope].resolve()
                path = (root / name / "SKILL.md").resolve()
                if path.is_relative_to(root) and path.is_file():
                    with path.open("r", encoding="utf-8", errors="replace") as handle:
                        skills.append(handle.read(8000))
        last = self.state["jobs"].get(agent["id"], {}).get("summary", "")
        system = ("You are an autonomous agent executing the user's saved routine. "
                  "Work inside the assigned computer/workspace. Use only the tools provided. "
                  "For desktop actions observe first and use the returned frame ID and screenshot coordinates. "
                  "If no tool is needed, respond with a concise result. "
                  "If native tools are unavailable, emit exactly one JSON object "
                  '{"tool_call":"name","arguments":{...}}. Available tools: '
                  + json.dumps(tools, ensure_ascii=False))
        messages = [{"role": "system", "content": system + "\n" + agent.get("system_prompt", "") + "\n" + "\n".join(skills)},
                    {"role": "user", "content": agent["routine_prompt"] + ("\nPrevious routine result: " + last[:4000] if last else "")}]
        native = True
        for _ in range(16):
            if event.is_set():
                raise RuntimeError("Routine cancelled.")
            payload = {"model": model, "messages": messages, "stream": False, "max_tokens": 1024, "temperature": 0.2}
            if native:
                payload["tools"] = tools
            try:
                response = request_json(base + "/v1/chat/completions", payload, timeout=120)
            except urllib.error.HTTPError as error:
                if native and error.code in (400, 422):
                    native = False
                    continue
                raise
            message = response["choices"][0]["message"]
            text = message.get("content") or ""
            calls = message.get("tool_calls") or []
            inline = False
            if not calls:
                try:
                    parsed = json.loads(text.strip().removeprefix("```json").removesuffix("```").strip())
                    if isinstance(parsed, dict) and "tool_call" in parsed:
                        inline = True
                        calls = [{"id": "inline", "function": {"name": parsed["tool_call"], "arguments": json.dumps(parsed.get("arguments", {}))}}]
                except (ValueError, TypeError):
                    pass
            if not calls:
                return text[:16000]
            if len(calls) > 8:
                raise RuntimeError("Too many tool calls in one model round.")
            messages.append({"role": "assistant", "content": text} if inline else
                            {"role": "assistant", "content": text or None, "tool_calls": calls})
            latest_image = None
            for call in calls[:8]:
                fn = call["function"]
                name = fn["name"]
                try:
                    if name not in names or event.is_set():
                        raise ValueError("Tool unavailable or routine cancelled.")
                    args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
                    result = self.tool(agent, name, args, event)
                except Exception as error:
                    result = {"error": str(error)}
                image = result.pop("image_url", None)
                result_text = json.dumps(result, ensure_ascii=False)[:32000]
                if inline:
                    messages.append({"role": "user", "content": "[Tool result] " + result_text})
                else:
                    messages.append({"role": "tool", "tool_call_id": call["id"], "content": result_text})
                if image:
                    latest_image = image
            if latest_image:
                # Complete every tool result before sending the visual feedback.
                # A fresh frame supersedes earlier images and reduces prompt cost.
                messages = [item for item in messages if not isinstance(item.get("content"), list)]
                messages.append({"role": "user", "content": [{"type": "text", "text": "Latest desktop frame"},
                                                             {"type": "image_url", "image_url": {"url": latest_image}}]})
        raise RuntimeError("Routine reached its 16-round tool budget.")

    def run(self, agent_id, event):
        with self.lock:
            self.state["jobs"][agent_id]["status"] = "running"
            self.persist()
        try:
            summary = self.plan(self.agent(agent_id), event)
            status, error = ("cancelled", None) if event.is_set() else ("completed", None)
        except Exception as exc:
            summary, status, error = "", "cancelled" if event.is_set() else "error", str(exc)[:2000]
        with self.lock:
            job = self.state["jobs"][agent_id]
            entry = {"run_id": job["run_id"], "started_at": job["started_at"], "finished_at": int(time.time()),
                     "status": status, "summary": summary, "error": error}
            history = (job.get("history", []) + [entry])[-20:]
            job.update(entry, history=history)
            self.running.pop(agent_id, None)
            self.persist()

    def interactive(self, agent_id, tool, args):
        with self.lock:
            event = threading.Event()
            existing = self.computer_cancel.get(agent_id)
            if existing:
                raise RuntimeError("A computer action is already running for this agent.")
            if agent_id in self.running:
                self.running[agent_id].set()  # manual interaction takes over the computer
            self.computer_cancel[agent_id] = event
        try:
            return self.computers.execute(self.agent(agent_id), tool, args, event.is_set, interactive=True)
        finally:
            with self.lock:
                self.computer_cancel.pop(agent_id, None)


def handler(runtime, token):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def reply(self, status, payload):
            body = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if not hmac.compare_digest(self.headers.get("Authorization", ""), f"Bearer {token}"):
                return self.reply(401, {"error": "Unauthorized"})
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 512 * 1024:
                    raise ValueError("Invalid request size.")
                data = json.loads(self.rfile.read(size))
                if self.path == "/status":
                    result = runtime.status()
                elif self.path == "/enable":
                    result = runtime.set_enabled(data["enabled"])
                elif self.path == "/run":
                    result = runtime.claim(data["agent_id"], manual=True)
                elif self.path == "/cancel":
                    result = runtime.cancel(data["agent_id"])
                elif self.path == "/computer_stop":
                    result = runtime.stop_computer(data["agent_id"])
                elif self.path == "/computer":
                    result = runtime.interactive(data["agent_id"], data["tool"], data.get("args", {}))
                else:
                    return self.reply(404, {"error": "Unknown runtime operation"})
                self.reply(200, result)
            except Exception as exc:
                self.reply(400, {"error": str(exc)})
    return Handler


def lock_instance(path):
    handle = path.open("a+b")
    handle.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            if path.stat().st_size == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return handle
    except OSError:
        handle.close()
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    workspace = Path(parser.parse_args().workspace).resolve()
    directory = workspace / "agents" / "runtime"
    directory.mkdir(parents=True, exist_ok=True)
    lock = lock_instance(directory / "daemon.lock")
    if lock is None:
        return
    runtime = AgentRuntime(workspace)
    token = secrets.token_urlsafe(32)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(runtime, token))
    atomic_json(directory / "endpoint.json", {"port": server.server_port, "token": token, "pid": os.getpid()})
    def scheduler():
        while True:
            try:
                runtime.tick()
            except Exception as exc:
                print(f"Agent scheduler error: {exc}", flush=True)
            time.sleep(3)
    threading.Thread(target=scheduler, daemon=True).start()
    try:
        server.serve_forever()
    finally:
        lock.close()


if __name__ == "__main__":
    main()
