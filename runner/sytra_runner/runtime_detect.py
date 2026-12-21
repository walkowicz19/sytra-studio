"""Locate llama.cpp, Ollama, LM Studio, and Sytra Helix MoE engine."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

LLAMA_CPP_RELEASE = "b13489"
LLAMA_CPP_INSTALL_DIR = Path(".tools/llama.cpp-bin") / LLAMA_CPP_RELEASE


def _command_override(env_name: str) -> list[str] | None:
    import shlex

    value = os.environ.get(env_name)
    return shlex.split(value, posix=os.name != "nt") if value else None


def _existing_file(*candidates: Path) -> Path | None:
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def extra_runtime_roots() -> list[Path]:
    """Search the MCP install home and an optional source checkout.

    MCP runs with workspace ``~/.sytra``, which does not contain
    ``.tools/llama.cpp`` or ``target-build/sytra-engine``. Point
    ``SYTRA_SOURCE_ROOT`` or ``~/.sytra/.sytra-source-root`` at the git
    checkout so planning still finds those binaries.
    """
    roots: list[Path] = []
    for env_name in ("SYTRA_SOURCE_ROOT", "SYTRA_WORKSPACE"):
        value = os.environ.get(env_name)
        if value:
            roots.append(Path(value))
    home_sytra = Path.home() / ".sytra"
    roots.append(home_sytra)
    pointer = home_sytra / ".sytra-source-root"
    try:
        text = pointer.read_text(encoding="utf-8").splitlines()[0].strip()
    except (OSError, IndexError):
        text = ""
    if text and not text.startswith("#"):
        roots.append(Path(text))
    return roots


def project_roots(project_root: Path | None = None) -> list[Path]:
    roots: list[Path] = []
    if project_root is not None:
        roots.append(Path(project_root).resolve())
    roots.append(Path.cwd())
    roots.append(Path(__file__).resolve().parents[2])
    roots.extend(extra_runtime_roots())
    seen: set[Path] = set()
    unique: list[Path] = []
    for root in roots:
        try:
            resolved = root.resolve()
        except OSError:
            continue
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def find_llama_server(project_root: Path | None = None) -> list[str] | None:
    override = _command_override("SYTRA_LLAMA_SERVER")
    if override:
        return override
    roots = project_roots(project_root)
    names = ("llama-server.exe", "llama-server")
    def provisioned(root: Path) -> Path | None:
        directory = root / LLAMA_CPP_INSTALL_DIR
        if (directory / ".provision-ok").is_file():
            return _existing_file(*(directory / name for name in names))
        return None

    if roots and (found := provisioned(roots[0])):
        return [str(found)]
    executable = shutil.which("llama-server") or shutil.which("llama-server.exe")
    if executable:
        return [executable]

    suffixes = (
        Path(".tools/llama.cpp/build/bin/Release"),
        Path(".tools/llama.cpp/build/bin/Debug"),
        Path(".tools/llama.cpp/build/bin"),
        Path(".tools/llama.cpp-bin"),
    )
    for root in roots:
        if found := provisioned(root):
            return [str(found)]
        for suffix in suffixes:
            for name in names:
                found = _existing_file(root / suffix / name)
                if found:
                    return [str(found)]
    return None


def llama_server_lib_dir(launcher: list[str] | None) -> Path | None:
    if not launcher:
        return None
    for token in launcher[:2]:
        path = Path(token)
        if not path.is_file():
            continue
        if path.name.lower().startswith("python"):
            continue
        return path.parent
    path = Path(launcher[0])
    if path.is_file():
        return path.parent
    return None


def prepend_runtime_path(env: dict[str, str], launcher: list[str] | None) -> dict[str, str]:
    """Put CUDA runtime DLLs next to llama-server or sytra-engine on PATH (Windows)."""
    updated = dict(env)
    lib_dir = llama_server_lib_dir(launcher)
    if lib_dir is None:
        return updated
    current = updated.get("PATH", "")
    prefix = str(lib_dir)
    if prefix.lower() not in current.lower():
        updated["PATH"] = prefix + os.pathsep + current
    return updated


def _well_known_ollama() -> list[Path]:
    local = Path(os.environ.get("LOCALAPPDATA", ""))
    home = Path.home()
    return [
        local / "Programs" / "Ollama" / "ollama.exe",
        Path(r"C:\Program Files\Ollama\ollama.exe"),
        home / "AppData" / "Local" / "Programs" / "Ollama" / "ollama.exe",
    ]


def _well_known_lms() -> list[Path]:
    home = Path.home()
    local = Path(os.environ.get("LOCALAPPDATA", ""))
    return [
        home / ".lmstudio" / "bin" / "lms.exe",
        local / "LM-Studio" / "lms.exe",
        Path(r"C:\Program Files\LM Studio\lms.exe"),
    ]


def find_ollama() -> str | None:
    exe = shutil.which("ollama") or shutil.which("ollama.exe")
    if exe:
        return exe
    found = _existing_file(*_well_known_ollama())
    return str(found) if found else None


def find_lm_studio() -> str | None:
    exe = shutil.which("lms") or shutil.which("lms.exe")
    if exe:
        return exe
    found = _existing_file(*_well_known_lms())
    return str(found) if found else None


def find_sytra_engine(project_root: Path | None = None) -> list[str] | None:
    override = _command_override("SYTRA_ENGINE_COMMAND")
    if override:
        return override
    executable = shutil.which("sytra-engine") or shutil.which("sytra-engine.exe")
    if executable:
        return [executable]

    candidates = (
        Path("target-build/release/sytra-engine.exe"),
        Path("target-build/release/sytra-engine"),
        Path("target-build/debug/sytra-engine.exe"),
        Path("target-build/debug/sytra-engine"),
        Path("target/release/sytra-engine.exe"),
        Path("target/release/sytra-engine"),
        Path("target/debug/sytra-engine.exe"),
        Path("target/debug/sytra-engine"),
        Path("bin/sytra-engine.exe"),
        Path("bin/sytra-engine"),
    )
    for root in project_roots(project_root):
        for suffix in candidates:
            found = _existing_file(root / suffix)
            if found:
                return [str(found)]
    return None


def llama_server_provision_hint(project_root: Path | None = None) -> str:
    root = Path(project_root).resolve() if project_root is not None else Path.cwd()
    script = Path(__file__).resolve().parents[1] / "scripts" / "provision_llama_cpp.py"
    return (
        "llama-server was not found. Run "
        f"`python {script} --project-root {root}`, install llama.cpp on PATH, "
        "set SYTRA_LLAMA_SERVER, or set SYTRA_SOURCE_ROOT / ~/.sytra/.sytra-source-root "
        "to a checkout that already has .tools/llama.cpp."
    )
