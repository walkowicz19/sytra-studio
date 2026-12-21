"""Download a pinned llama.cpp CUDA build into .tools (gitignored)."""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sytra_runner.runtime_detect import LLAMA_CPP_INSTALL_DIR, LLAMA_CPP_RELEASE
from sytra_runner.subprocess_utils import silent_subprocess_kwargs

RELEASE = LLAMA_CPP_RELEASE
CUDA = "13.5"
BASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{RELEASE}"
SERVER_ZIP = f"llama-{RELEASE}-bin-win-cuda-{CUDA}-x64.zip"
CUDART_ZIP = f"cudart-llama-bin-win-cuda-{CUDA}-x64.zip"
CHECKSUMS = {
    SERVER_ZIP: "cc709e3456156fa67d951a5b745989fd89dfa738ffdaa4fdadba1c80bbf4375f",
    CUDART_ZIP: "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
}


def _download_file(url: str, dest: Path) -> None:
    print(f"Downloading {url}", flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=600) as response, dest.open("wb") as handle:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
            digest.update(chunk)
    if digest.hexdigest() != CHECKSUMS[dest.name]:
        raise RuntimeError(f"SHA-256 mismatch for {dest.name}")


def _extract(zip_path: Path, dest: Path) -> None:
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(dest)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=None)
    args = parser.parse_args(argv)
    root = Path(args.project_root).resolve() if args.project_root else Path(__file__).resolve().parents[2]
    dest = root / LLAMA_CPP_INSTALL_DIR
    dest.mkdir(parents=True, exist_ok=True)
    server = dest / "llama-server.exe"
    stamp = dest / ".provision-ok"
    if stamp.is_file() and server.is_file() and any(dest.glob("cudart64*.dll")):
        print(server)
        return 0
    stamp.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix="sytra-llama-") as tmp:
        tmp_path = Path(tmp)
        for name in (SERVER_ZIP, CUDART_ZIP):
            zip_path = tmp_path / name
            _download_file(f"{BASE}/{name}", zip_path)
            _extract(zip_path, dest)
    if not server.is_file() or not any(dest.glob("cudart64*.dll")):
        print("llama-server.exe or CUDA runtime DLLs missing after extract", file=sys.stderr)
        return 1
    result = subprocess.run([str(server), "--version"], capture_output=True, text=True,
                            timeout=30, **silent_subprocess_kwargs())
    if result.returncode != 0 or RELEASE[1:] not in result.stdout + result.stderr:
        print("Installed llama-server did not report the expected build: " + result.stderr, file=sys.stderr)
        return 1
    stamp.write_text(RELEASE, encoding="utf-8")
    print(server)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
