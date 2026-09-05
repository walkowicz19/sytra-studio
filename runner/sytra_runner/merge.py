"""Headless merge entrypoint.

Runs a real mergekit merge. Missing mergekit or any merge failure is an
error — never a simulated success.
"""
from __future__ import annotations

import os
import sys
import subprocess
import traceback
from typing import Any

from . import telemetry
from .config import MergeConfig
from .performance.hardware import detect_hardware
from .performance.planner import merge_plan, apply_cpu_threads
from .performance.checkpoints import checkpoint_memory_gb, checkpoint_fingerprint, materialization_ready
from .adapters import adapter_metadata
from .xet_safety import apply_runtime_safety, child_process_env

apply_runtime_safety()

# Check if mergekit is installed
try:
    import mergekit
    HAS_MERGEKIT = True
except ImportError:
    HAS_MERGEKIT = False


TASK_VECTOR_METHODS = ("ties", "dare_ties", "task_arithmetic")

# A true fine-tune differs from its base by ~1-2% relative weight norm; a
# continued-pretrained lineage (e.g. Qwen2.5-Coder vs Qwen2.5) by ~120%.
# Anything above this is not a fine-tune of the declared base.
KINSHIP_MAX_REL_DELTA = 0.25
KINSHIP_PROBE_TENSORS = (
    "model.layers.0.self_attn.q_proj.weight",
    "model.norm.weight",
)


def _local_snapshot(model_ref: str) -> str | None:
    """Local directory of a model — a path as-is, or the HF cache snapshot
    if already downloaded. None if not available locally (we never download
    just for the preflight)."""
    if os.path.isdir(model_ref):
        return model_ref
    hf_home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    repo_dir = os.path.join(hf_home, "hub", "models--" + model_ref.replace("/", "--"), "snapshots")
    if not os.path.isdir(repo_dir):
        return None
    ref = os.path.join(os.path.dirname(repo_dir), "refs", "main")
    if os.path.isfile(ref):
        from pathlib import Path
        revision = Path(ref).read_text(encoding="utf-8").strip()
        snapshot = os.path.join(repo_dir, revision)
        return snapshot if os.path.isdir(snapshot) else None
    snaps = [os.path.join(repo_dir, d) for d in os.listdir(repo_dir)]
    snaps = [s for s in snaps if os.path.isdir(s)]
    return snaps[0] if len(snaps) == 1 else None


def _probe_tensor(snapshot: str, name: str):
    import json as _json

    from safetensors import safe_open

    index_path = os.path.join(snapshot, "model.safetensors.index.json")
    if os.path.exists(index_path):
        weight_map = _json.load(open(index_path))["weight_map"]
        shard = weight_map.get(name)
        if shard is None:
            return None
        shard_path = os.path.join(snapshot, shard)
    else:
        shard_path = os.path.join(snapshot, "model.safetensors")
        if not os.path.exists(shard_path):
            return None
    with safe_open(shard_path, framework="pt") as f:
        if name not in f.keys():
            return None
        return f.get_tensor(name).float()


def check_task_vector_kinship(config: MergeConfig) -> str | None:
    """For ties/dare_ties/task_arithmetic: verify each model really is a
    fine-tune of the base by measuring relative weight deltas on sampled
    tensors. Returns an error message when a model is a different lineage,
    None when the merge may proceed (or the check cannot run locally)."""
    if config.merge_method not in TASK_VECTOR_METHODS or not config.base_model:
        return None

    base_snap = _local_snapshot(config.base_model)
    if base_snap is None:
        telemetry.emit_log(
            "kinship preflight skipped: base model not in local cache yet", stream="stderr"
        )
        return None

    try:
        for entry in config.models:
            model_ref = entry["model"] if isinstance(entry, dict) else entry
            snap = _local_snapshot(model_ref)
            if snap is None:
                continue
            deltas = []
            for tensor_name in KINSHIP_PROBE_TENSORS:
                base_t = _probe_tensor(base_snap, tensor_name)
                model_t = _probe_tensor(snap, tensor_name)
                if base_t is None or model_t is None or base_t.shape != model_t.shape:
                    continue
                rel = ((model_t - base_t).norm() / (base_t.norm() + 1e-8)).item()
                deltas.append(rel)
            if deltas and min(deltas) > KINSHIP_MAX_REL_DELTA:
                return (
                    f"'{model_ref}' is not a fine-tune of base '{config.base_model}' "
                    f"(relative weight delta {min(deltas):.2f}, fine-tunes are < {KINSHIP_MAX_REL_DELTA}). "
                    f"A {config.merge_method} merge across lineages produces a broken model. "
                    f"Use slerp to interpolate related models directly, or pick a base the "
                    f"models were actually fine-tuned from."
                )
    except Exception as exc:
        telemetry.emit_log(f"kinship preflight inconclusive: {exc}", stream="stderr")
    return None


def get_system_resources() -> tuple[int, float]:
    import multiprocessing
    import sys
    
    cores = multiprocessing.cpu_count()
    ram_gb = 16.0  # default fallback
    
    if sys.platform == "win32":
        import ctypes
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        try:
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                ram_gb = stat.ullTotalPhys / (1024 ** 3)
        except Exception:
            pass
    else:
        try:
            ram_gb = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / (1024 ** 3)
        except Exception:
            pass
            
    return cores, ram_gb


def estimate_model_params_from_path(model_path: str) -> float:
    if not os.path.exists(model_path):
        return 0.0
    total_bytes = 0
    if os.path.isdir(model_path):
        for root, _, files in os.walk(model_path):
            for f in files:
                if f.endswith((".safetensors", ".bin", ".pt")):
                    total_bytes += os.path.getsize(os.path.join(root, f))
    elif os.path.isfile(model_path):
        total_bytes = os.path.getsize(model_path)
    
    return total_bytes / (2 * 1024 * 1024 * 1024)


def estimate_model_params(model_ref: str) -> float:
    if os.path.exists(model_ref):
        return estimate_model_params_from_path(model_ref)
    
    import re
    m = re.search(r'[-_]([0-9]+[.]?[0-9]*)[bb]', model_ref.lower())
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    return 7.0


def configure_safety_limits(model_refs: list[str]) -> tuple[int, dict[str, str]]:
    cores, ram_gb = get_system_resources()

    # Always stay below the desktop compositor. High-RAM machines still
    # page if Xet or mergekit over-commits; NORMAL priority made that freeze
    # the UI on Linux and macOS as well as Windows.
    apply_runtime_safety()
    if ram_gb <= 16.5:
        threads = min(2, cores)
        category = "Severe Control (8-16GB RAM)"
    elif ram_gb <= 32.5:
        threads = min(4, max(2, cores // 2))
        category = "Strict Control (32GB RAM)"
    elif ram_gb <= 64.5:
        threads = min(8, max(4, cores - 2))
        category = "Balanced Control (64GB RAM)"
    else:
        threads = min(8, max(4, cores - 1))
        category = "Capped threads (>64GB RAM)"

    # Create thread environment dictionary
    env_vars = {
        "OMP_NUM_THREADS": str(threads),
        "MKL_NUM_THREADS": str(threads),
        "OPENBLAS_NUM_THREADS": str(threads),
        "VECLIB_MAXIMUM_THREADS": str(threads),
        "NUMEXPR_NUM_THREADS": str(threads),
    }
    
    # Apply to current process environment
    for k, v in env_vars.items():
        os.environ[k] = v
        
    try:
        import torch
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(threads)
    except ImportError:
        pass

    # 2. Check model parameters and print warnings
    warnings = []
    for ref in model_refs:
        params = estimate_model_params(ref)
        if ram_gb <= 16.5 and params >= 6.5:
            warnings.append(
                f"WARNING: Model '{ref}' (~{params:.1f}B params) exceeds recommended memory size for {category}. "
                f"Merging or converting this model may cause high paging and system slowdown."
            )
        elif ram_gb <= 32.5 and params >= 12.5:
            warnings.append(
                f"WARNING: Model '{ref}' (~{params:.1f}B params) exceeds recommended memory size for {category}."
            )
        elif ram_gb <= 64.5 and params >= 29.5:
            warnings.append(
                f"WARNING: Model '{ref}' (~{params:.1f}B params) exceeds recommended memory size for {category}."
            )

    for w in warnings:
        telemetry.emit_log(w, stream="stderr")
        print(w, file=sys.stderr)

    return threads, env_vars


def _merge_lora_adapter(adapter_path: str, base_model: str, output_path: str, *, plan=None, dtype="bfloat16"):
    import gc
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    apply_runtime_safety()
    if dtype not in {"bfloat16", "float16", "float32"}:
        raise ValueError(f"Unsupported materialization dtype: {dtype}")
    if plan is None:
        hw = detect_hardware(torch)
        snapshot = _local_snapshot(base_model)
        size = checkpoint_memory_gb(snapshot, dtype) if snapshot else None
        plan = merge_plan(hw, {}, adapter_memory_gb=size * 1.5 if size is not None else None)
    apply_cpu_threads(plan.cpu_threads, torch)
    
    telemetry.emit_log(f"Merging LoRA adapter {adapter_path} into base model {base_model}...", stream="stdout")
    
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=getattr(torch, dtype),
        low_cpu_mem_usage=True,
        device_map={"": torch.cuda.current_device()} if plan.adapter_materialization_device == "cuda" else "cpu"
    )
    gc.collect()
    
    model = PeftModel.from_pretrained(model, adapter_path).merge_and_unload(safe_merge=True)
    gc.collect()
    
    os.makedirs(output_path, exist_ok=True)
    model.save_pretrained(output_path, safe_serialization=True, max_shard_size="1GB")
    
    tokenizer_source = adapter_path if os.path.isfile(os.path.join(adapter_path, "tokenizer_config.json")) else base_model
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    tokenizer.save_pretrained(output_path)
    telemetry.emit_log(f"LoRA merge completed: saved to {output_path}", stream="stdout")


def write_mergekit_config(config_path: str, *, hardware=None) -> str:
    """Translate a Sytra merge.yaml into a mergekit-native config.

    Sytra-only keys (version, op_id, compat, output) are dropped. The
    `tokenizer:` section is dropped when source == base: the models share
    the base tokenizer, mergekit copies it by default, and mergekit's
    tokenizer-merge path (PermutedEmbeddings) crashes on `tokens: None`
    when the section is present without token overrides.
    """
    import yaml

    with open(config_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    mk = {
        k: raw[k]
        for k in ("merge_method", "base_model", "dtype", "models", "parameters", "slices")
        if raw.get(k) is not None
    }
    tok_source = (raw.get("tokenizer") or {}).get("source")
    if tok_source and tok_source != "base":
        mk["tokenizer_source"] = tok_source

    # Preprocess models to merge any LoRA adapters
    models = mk.get("models") or []
    for model_entry in models:
        model_ref = model_entry.get("model") if isinstance(model_entry, dict) else model_entry
        if not model_ref or not isinstance(model_ref, str):
            continue
        
        if os.path.isdir(model_ref) and os.path.exists(os.path.join(model_ref, "adapter_config.json")):
            import hashlib
            import json
            import tempfile
            from pathlib import Path
            from .backends.unsloth_sft import _dependency_versions

            info = adapter_metadata(model_ref)
            base_model = info["base_model_name_or_path"]
            snapshot = _local_snapshot(base_model)
            if info.get("revision"):
                if os.path.isdir(base_model):
                    raise ValueError("A local base with an adapter revision requires an explicitly pinned snapshot")
                from huggingface_hub import snapshot_download
                snapshot = snapshot_download(base_model, revision=info["revision"])
            dtype = raw.get("dtype", "bfloat16")
            base_hash = checkpoint_fingerprint(snapshot) if snapshot else None
            cache_key = hashlib.sha256(json.dumps({"base": base_hash, "adapter": info["sha256"],
                "dtype": dtype, "runtime": _dependency_versions()}, sort_keys=True).encode()).hexdigest()
            cache_root = Path(config_path).resolve().parent / "materialized_adapters"
            cache_root.mkdir(parents=True, exist_ok=True)
            cached = cache_root / cache_key
            if base_hash and materialization_ready(cached, cache_key):
                temp_dir = str(cached)
                telemetry.emit_event("adapter_cache", {"hit": True, "key": cache_key})
            else:
                temp_dir = tempfile.mkdtemp(prefix="materializing-", dir=cache_root)
                hw = hardware or detect_hardware()
                size = checkpoint_memory_gb(snapshot, dtype) if snapshot else None
                adapter_plan = merge_plan(hw, raw.get("performance") or {}, adapter_memory_gb=size * 1.5 if size is not None else None)
                telemetry.emit_event("adapter_materialization_plan", adapter_plan.to_dict())
                _merge_lora_adapter(model_ref, snapshot or base_model, temp_dir, plan=adapter_plan, dtype=dtype)
                (Path(temp_dir) / ".sytra-complete.json").write_text(json.dumps({"key": cache_key}), encoding="utf-8")
                if base_hash and not cached.exists():
                    Path(temp_dir).rename(cached)
                    temp_dir = str(cached)
                telemetry.emit_event("adapter_cache", {"hit": False, "key": cache_key, "reusable": bool(base_hash)})

            if isinstance(model_entry, dict):
                model_entry["model"] = temp_dir
            else:
                idx = models.index(model_entry)
                models[idx] = temp_dir

    out_path = config_path + ".mergekit.yaml"
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(mk, f, sort_keys=False)
    return out_path


def mergekit_cmd() -> list[str]:
    """Invoke mergekit as a module through THIS interpreter.

    Never use the mergekit-yaml.exe console-script shim: on Windows the
    shim re-executes via the shebang embedded at install time, which can
    point at a different interpreter (e.g. uv's build python after a
    git+https install) that lacks the merge stack — producing a nested,
    wedged process chain instead of a merge.
    """
    return [sys.executable, "-m", "mergekit.scripts.run_yaml"]


def mergekit_memory_flags() -> list[str]:
    """Keep mergekit from mapping entire checkpoints into RAM on any OS."""
    return [
        "--lazy-unpickle",
        "--low-cpu-memory",
        "--out-shard-size",
        "1B",
    ]


def run_real_merge(config: MergeConfig, config_path: str) -> int:
    """Execute real mergekit merge using mergekit-yaml CLI."""
    import re

    op_id = config.op_id or "00000000-0000-0000-0000-000000000000"
    model_path = config.output.get("model_path", "./merged")

    telemetry.emit_starting(op_id, {
        "protocol_version": 1,
        "op": "merge",
        "method": config.merge_method,
        "models": len(config.models),
    })

    # Shared progress state: the output-parsing loop moves it forward, the
    # heartbeat re-emits it every few seconds so long silent phases
    # (multi-GB downloads, shard writes) never look like a freeze.
    # Refuse lineage-mismatched task-vector merges before spending an hour
    # producing a broken model.
    kinship_error = check_task_vector_kinship(config)
    if kinship_error:
        telemetry.emit_error(kinship_error)
        return 1

    state = {"progress": 0.02, "stage": "downloading_models"}
    telemetry.emit_event("stage", {"stage": state["stage"]})
    telemetry.emit_metric(progress=state["progress"], stage=state["stage"])

    apply_runtime_safety()
    env = child_process_env()
    env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = env.get("HF_HUB_DISABLE_IMPLICIT_TOKEN", "0")

    model_refs = [entry["model"] if isinstance(entry, dict) else entry for entry in config.models]
    if config.base_model:
        model_refs.append(config.base_model)
    hardware = detect_hardware()
    sizes = []
    for ref in model_refs:
        snapshot = _local_snapshot(ref)
        sizes.append(checkpoint_memory_gb(snapshot, config.dtype) if snapshot else None)
    expected_ram = sum(sizes) * 1.5 if sizes and all(size is not None for size in sizes) else None
    plan = merge_plan(hardware, config.performance, estimated_ram_gb=expected_ram)
    env.update(apply_cpu_threads(plan.cpu_threads))
    telemetry.emit_event("hardware_profile", hardware.to_dict())
    telemetry.emit_event("merge_plan", plan.to_dict())
    mergekit_config = write_mergekit_config(config_path, hardware=hardware)
    # Materialized adapters can now be compared numerically with their base.
    # Repeat the lineage gate after resolving them, before launching MergeKit.
    import dataclasses
    import yaml
    with open(mergekit_config, encoding="utf-8") as handle:
        resolved_models = yaml.safe_load(handle).get("models", config.models)
    kinship_error = check_task_vector_kinship(dataclasses.replace(config, models=resolved_models))
    if kinship_error:
        raise ValueError(kinship_error)
    cmd = [
        *mergekit_cmd(),
        mergekit_config,
        str(model_path),
        "--allow-crimes",
        *plan.flags(),
    ]

    # stdin MUST be detached: the GUI host has no console, so any prompt
    # (gated model, license ack) would block the merge forever otherwise.
    process = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        # Windows defaults text pipes to cp1252, which cannot decode
        # tqdm's UTF-8 block glyphs (e.g. \xe2\x96\x8f "▏") — the reader
        # would crash mid-merge with 'charmap' codec errors.
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
    )

    def snapshot():
        return {"progress": round(state["progress"], 3), "stage": state["stage"]}

    with telemetry.Heartbeat(snapshot):
        if process.stdout:
            for line in process.stdout:
                line_str = line.strip()
                if not line_str:
                    continue

                lower = line_str.lower()
                m = re.search(r"(\d+)%", line_str)
                if m:
                    percent = int(m.group(1)) / 100.0
                    if any(x in lower for x in ("fetch", "download")):
                        # Downloads: 2% - 45%
                        stage, progress = "downloading_models", 0.02 + percent * 0.43
                    elif "load" in lower or "warmup" in lower:
                        # Loading weights into memory: 45% - 55%
                        stage, progress = "loading_models", 0.45 + percent * 0.10
                    elif any(x in lower for x in ("writ", "sav", "shard", "copy")):
                        # Writing output shards: 85% - 99%
                        stage, progress = "writing_shards", 0.85 + percent * 0.14
                    else:
                        # The merge computation itself: 55% - 85%
                        stage, progress = "merging_tensors", 0.55 + percent * 0.30
                    # Progress must never move backwards when phases interleave.
                    if progress > state["progress"]:
                        state["progress"] = progress
                        state["stage"] = stage
                        telemetry.emit_metric(progress=round(progress, 3), stage=stage)
                elif "merging" in lower or "executing" in lower:
                    if state["stage"] != "merging_tensors":
                        state["stage"] = "merging_tensors"
                        state["progress"] = max(state["progress"], 0.55)
                        telemetry.emit_event("stage", {"stage": "merging_tensors"})

                telemetry.emit_log(line_str, stream="stdout")

    ret_code = process.wait()
    if ret_code != 0:
        raise RuntimeError(f"mergekit-yaml exited with code {ret_code}")

    from pathlib import Path
    import json
    from .backends.unsloth_sft import _dependency_versions
    versions = _dependency_versions()
    import importlib.metadata
    versions["mergekit"] = importlib.metadata.version("mergekit")
    (Path(model_path) / "sytra-provenance.json").write_text(json.dumps({
        "versions": versions, "hardware": hardware.to_dict(), "merge_plan": plan.to_dict(),
    }, indent=2), encoding="utf-8")
    telemetry.emit_metric(progress=1.0, stage="finished")
    telemetry.emit_done({
        "model_path": str(model_path),
        "method": config.merge_method,
        "models": len(config.models),
    })
    return 0


def run(config_path: str) -> int:
    """Merge dispatcher."""
    try:
        config = MergeConfig.load(config_path)
    except Exception as exc:
        telemetry.emit_error(f"Failed to load merge config: {exc}", traceback.format_exc())
        return 1

    if not HAS_MERGEKIT:
        telemetry.emit_error(
            "mergekit is not installed in this Python environment. "
            "Provision the merge env (.sytra-envs/merge-env) before starting a merge."
        )
        return 1

    try:
        return run_real_merge(config, config_path)
    except Exception as exc:
        telemetry.emit_error(f"Merge failed: {exc}", traceback.format_exc())
        return 1


def main() -> int:
    if len(sys.argv) < 2:
        telemetry.emit_error("usage: python -m sytra_runner.merge <merge.yaml>")
        return 2
    return run(sys.argv[1])


if __name__ == "__main__":
    sys.exit(main())
