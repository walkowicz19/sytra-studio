"""Loaders for run.yaml / merge.yaml (Contracts 1 and 2).

These dataclasses mirror the Rust structs in
crates/sytra-contracts/src/{run_config,merge_config}.rs field-for-field so
the two implementations can be diffed by eye and tested against the same
golden fixtures.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

SUPPORTED_VERSION = 1

TRAIN_MODES = {
    "sft", "dpo", "cpo", "orpo", "grpo", "online_dpo", "xpo",
    "rlhf_reinforce", "ppo",
}
DATA_SOURCES = {"hf", "local", "synthetic", "klayer", "multi"}
ADAPTER_TYPES = {"lora", "dora", "qlora", "full", "qat"}
SCHEDULES = {"cosine", "linear", "constant"}
BACKEND_KINDS = {"auto", "cuda", "rocm", "mps", "cpu"}

MERGE_METHODS = {
    "linear", "slerp", "ties", "dare_ties", "task_arithmetic",
    "passthrough", "moe",
}
TASK_VECTOR_METHODS = {"ties", "dare_ties", "task_arithmetic"}
VERDICTS = {"green", "amber", "red"}


class ConfigError(ValueError):
    """Raised when a run.yaml / merge.yaml fails to validate."""


def _require_version(raw: dict[str, Any]) -> int:
    version = raw.get("version")
    if version != SUPPORTED_VERSION:
        raise ConfigError(
            f"unsupported config version {version!r}; runner only accepts {SUPPORTED_VERSION}"
        )
    return version


@dataclass
class DataSpec:
    source: str
    jsonl_path: str | None
    fingerprint: str | None
    params: dict[str, Any]

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DataSpec":
        source = raw.get("source")
        if source not in DATA_SOURCES:
            raise ConfigError(f"unknown data.source: {source!r}")
        params = raw.get(source) or {}
        return cls(
            source=source,
            jsonl_path=raw.get("jsonl_path"),
            fingerprint=raw.get("fingerprint"),
            params=params,
        )


@dataclass
class RunConfig:
    version: int
    run_id: str | None
    train_mode: str
    model: str
    backend_kind: str
    judge_model: str | None
    data: DataSpec
    adapter: dict[str, Any]
    optim: dict[str, Any]
    train: dict[str, Any]
    algo: dict[str, Any]
    output: dict[str, Any]
    downloader: dict[str, Any] = field(default_factory=dict)
    init_adapter: str | None = None
    performance: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "RunConfig":
        _require_version(raw)
        train_mode = raw.get("train_mode")
        if train_mode not in TRAIN_MODES:
            raise ConfigError(f"unknown train_mode: {train_mode!r}")

        backend = raw.get("backend") or {}
        if backend.get("kind") not in BACKEND_KINDS:
            raise ConfigError(f"unknown backend.kind: {backend.get('kind')!r}")

        adapter = dict(raw.get("adapter") or {})
        if adapter.get("type") not in ADAPTER_TYPES:
            raise ConfigError(f"unknown adapter.type: {adapter.get('type')!r}")

        optim = dict(raw.get("optim") or {})
        train = dict(raw.get("train") or {})
        accumulation = [block[key] for block, key in (
            (optim, "grad_accumulation_steps"), (optim, "gradient_accumulation_steps"),
            (train, "gradient_accumulation_steps"), (train, "grad_accumulation_steps"),
        ) if key in block]
        if accumulation and any(value != accumulation[0] for value in accumulation):
            raise ConfigError("Conflicting gradient accumulation aliases")
        if accumulation:
            optim["grad_accumulation_steps"] = accumulation[0]
        optim.pop("gradient_accumulation_steps", None)
        train.pop("gradient_accumulation_steps", None)
        train.pop("grad_accumulation_steps", None)
        for name, value in (("batch_size", train.get("batch_size", 2)),
                            ("max_seq_len", train.get("max_seq_len", 2048)),
                            ("grad_accumulation_steps", optim.get("grad_accumulation_steps", 8))):
            if type(value) is not int or value <= 0:
                raise ConfigError(f"{name} must be a positive integer")
        if train.get("packing", "auto") != "auto" and not isinstance(train.get("packing"), bool):
            raise ConfigError("train.packing must be auto, true, or false")
        output = dict(raw.get("output") or {})
        legacy = output.pop("resume_from", None)
        if legacy and output.get("resume_from_checkpoint") and legacy != output["resume_from_checkpoint"]:
            raise ConfigError("Conflicting resume_from and resume_from_checkpoint")
        if legacy:
            output["resume_from_checkpoint"] = legacy
        for name, value in (("init_adapter", raw.get("init_adapter")),
                            ("resume_from_checkpoint", output.get("resume_from_checkpoint")),
                            ("resume_from", legacy)):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ConfigError(f"{name} must be a non-empty path or null")
        for name in ("max_steps", "epochs", "save_every"):
            if train.get(name) is not None and (type(train[name]) is not int or train[name] <= 0):
                raise ConfigError(f"train.{name} must be positive or null")
        if raw.get("init_adapter") and output.get("resume_from_checkpoint"):
            raise ConfigError("init_adapter and resume_from_checkpoint are mutually exclusive")
        from .performance.planner import validate_performance
        try:
            performance = validate_performance(raw.get("performance") or {})
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
        if optim.get("schedule") not in SCHEDULES:
            raise ConfigError(f"unknown optim.schedule: {optim.get('schedule')!r}")

        return cls(
            version=raw["version"],
            run_id=raw.get("run_id"),
            train_mode=train_mode,
            model=raw["model"],
            backend_kind=backend["kind"],
            judge_model=backend.get("judge_model"),
            data=DataSpec.from_dict(raw["data"]),
            adapter=adapter,
            optim=optim,
            train=train,
            algo=raw.get("algo") or {},
            output=output,
            downloader=raw.get("downloader") or {},
            init_adapter=raw.get("init_adapter"),
            performance=performance,
        )

    @classmethod
    def load(cls, path: str | Path) -> "RunConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        return cls.from_dict(raw)


@dataclass
class MergeConfig:
    version: int
    op_id: str | None
    merge_method: str
    base_model: str | None
    dtype: str
    models: list[dict[str, Any]]
    tokenizer: dict[str, Any]
    compat_verdict: str
    compat_fingerprint: str | None
    output: dict[str, Any]
    performance: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "MergeConfig":
        _require_version(raw)
        merge_method = raw.get("merge_method")
        if merge_method not in MERGE_METHODS:
            raise ConfigError(f"unknown merge_method: {merge_method!r}")

        compat = raw.get("compat") or {}
        verdict = compat.get("verdict")
        if verdict not in VERDICTS:
            raise ConfigError(f"unknown compat.verdict: {verdict!r}")
        if verdict == "red":
            raise ConfigError("compat.verdict is red; refusing to run merge")

        if merge_method in TASK_VECTOR_METHODS and not raw.get("base_model"):
            raise ConfigError(f"base_model is required for merge_method={merge_method!r}")

        models = raw.get("models") or []
        if len(models) > 3:
            raise ConfigError(f"model count {len(models)} exceeds the product cap of 3")
        if merge_method == "slerp" and len(models) > 2:
            raise ConfigError(f"slerp accepts at most 2 models, got {len(models)}")

        from .performance.planner import validate_performance
        return cls(
            version=raw["version"],
            op_id=raw.get("op_id"),
            merge_method=merge_method,
            base_model=raw.get("base_model"),
            dtype=raw["dtype"],
            models=models,
            tokenizer=raw.get("tokenizer") or {},
            compat_verdict=verdict,
            compat_fingerprint=compat.get("fingerprint"),
            output=raw.get("output") or {},
            performance=validate_performance(raw.get("performance") or {}),
        )

    @classmethod
    def load(cls, path: str | Path) -> "MergeConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        return cls.from_dict(raw)
