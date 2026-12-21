"""Read GGUF metadata without loading tensors.

Architecture, expert counts, and layer counts come from the file header —
never from the model file name.
"""
from __future__ import annotations

import re
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, BinaryIO

GGUF_MAGIC = b"GGUF"
_SPLIT_NAME = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def gguf_auxiliary_kind(path: str | Path) -> str | None:
    name = Path(path).name.lower()
    if "mmproj" in name or "projector" in name:
        return "projector"
    if name.startswith(("mtp-", "mtp_")) or re.search(r"(?:^|[._-])(?:lora|dflash\d*|draft)(?:[._-]|$)", name):
        return "adapter or draft"
    return None


def gguf_split_files(path: str | Path) -> list[Path]:
    """Resolve a split model to every sibling shard, in llama.cpp load order."""
    path = Path(path)
    match = _SPLIT_NAME.fullmatch(path.name)
    if not match:
        return [path]
    prefix, part, total = match.groups()
    count = int(total)
    if not 1 <= int(part) <= count:
        raise GgufMetadataError(f"Invalid GGUF shard name: {path.name}")
    files = [path.with_name(f"{prefix}-{i:05d}-of-{count:05d}{path.suffix}") for i in range(1, count + 1)]
    for shard in files:
        if not shard.is_file():
            raise GgufMetadataError(f"Missing GGUF shard: {shard.name}")
    return files

# https://github.com/ggerganov/ggml/blob/master/docs/gguf.md
GGUF_UINT8, GGUF_INT8, GGUF_UINT16, GGUF_INT16 = 0, 1, 2, 3
GGUF_UINT32, GGUF_INT32, GGUF_FLOAT32, GGUF_BOOL = 4, 5, 6, 7
GGUF_STRING, GGUF_ARRAY, GGUF_UINT64, GGUF_INT64, GGUF_FLOAT64 = 8, 9, 10, 11, 12

FILE_TYPE_NAMES = {
    0: "ALL_F32",
    1: "MOSTLY_F16",
    2: "MOSTLY_Q4_0",
    3: "MOSTLY_Q4_1",
    7: "MOSTLY_Q8_0",
    8: "MOSTLY_Q5_0",
    9: "MOSTLY_Q5_1",
    10: "MOSTLY_Q2_K",
    11: "MOSTLY_Q3_K_S",
    12: "MOSTLY_Q3_K_M",
    13: "MOSTLY_Q3_K_L",
    14: "MOSTLY_Q4_K_S",
    15: "MOSTLY_Q4_K_M",
    16: "MOSTLY_Q5_K_S",
    17: "MOSTLY_Q5_K_M",
    18: "MOSTLY_Q6_K",
}


class GgufMetadataError(ValueError):
    pass


@dataclass(frozen=True)
class GgufMetadata:
    architecture: str
    quantization: str | None
    n_layer: int | None
    n_head: int | None
    n_head_kv: int | None
    n_embd: int | None
    n_expert: int | None
    n_expert_used: int | None
    context_length: int | None
    vocab_size: int | None
    parameter_count: int | None
    chat_template: str | None
    bos_token: str | None
    eos_token: str | None
    stop_tokens: tuple[str, ...]
    raw: dict[str, Any]

    @property
    def is_moe(self) -> bool:
        return bool(self.n_expert and self.n_expert > 1)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["is_moe"] = self.is_moe
        return data

    def config_for_kv(self) -> dict[str, Any]:
        prefix = self.architecture
        head_dim = max(
            _positive(self.raw, f"{prefix}.attention.key_length") or 0,
            _positive(self.raw, f"{prefix}.attention.value_length") or 0,
        ) or None
        return {
            "num_hidden_layers": self.n_layer,
            "num_attention_heads": self.n_head,
            "num_key_value_heads": self.n_head_kv or self.n_head,
            "hidden_size": self.n_embd,
            "head_dim": head_dim,
        }


def _read_u32(handle: BinaryIO) -> int:
    data = handle.read(4)
    if len(data) != 4:
        raise GgufMetadataError("truncated GGUF integer")
    return struct.unpack("<I", data)[0]


def _read_u64(handle: BinaryIO) -> int:
    data = handle.read(8)
    if len(data) != 8:
        raise GgufMetadataError("truncated GGUF integer")
    return struct.unpack("<Q", data)[0]


def _read_string(handle: BinaryIO) -> str:
    length = _read_u64(handle)
    if length > 16 * 1024 * 1024:
        raise GgufMetadataError("GGUF string exceeds 16 MiB")
    raw = handle.read(length)
    if len(raw) != length:
        raise GgufMetadataError("truncated GGUF string")
    return raw.decode("utf-8", errors="replace")


def _read_value(handle: BinaryIO, value_type: int, *, depth: int = 0) -> Any:
    if depth > 4:
        raise GgufMetadataError("GGUF array nesting is too deep")
    if value_type == GGUF_UINT8:
        return handle.read(1)[0]
    if value_type == GGUF_INT8:
        return struct.unpack("<b", handle.read(1))[0]
    if value_type == GGUF_UINT16:
        return struct.unpack("<H", handle.read(2))[0]
    if value_type == GGUF_INT16:
        return struct.unpack("<h", handle.read(2))[0]
    if value_type == GGUF_UINT32:
        return _read_u32(handle)
    if value_type == GGUF_INT32:
        return struct.unpack("<i", handle.read(4))[0]
    if value_type == GGUF_FLOAT32:
        return struct.unpack("<f", handle.read(4))[0]
    if value_type == GGUF_BOOL:
        return handle.read(1)[0] != 0
    if value_type == GGUF_STRING:
        return _read_string(handle)
    if value_type == GGUF_UINT64:
        return _read_u64(handle)
    if value_type == GGUF_INT64:
        return struct.unpack("<q", handle.read(8))[0]
    if value_type == GGUF_FLOAT64:
        return struct.unpack("<d", handle.read(8))[0]
    if value_type == GGUF_ARRAY:
        item_type = _read_u32(handle)
        count = _read_u64(handle)
        if count > 2_000_000:
            raise GgufMetadataError("GGUF array is unreasonably large")
        return [_read_value(handle, item_type, depth=depth + 1) for _ in range(count)]
    raise GgufMetadataError(f"unsupported GGUF value type {value_type}")


def _positive(raw: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        value = raw.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and value > 0:
            return int(value)
        if isinstance(value, list):
            positive = [int(item) for item in value if isinstance(item, (int, float)) and not isinstance(item, bool) and item > 0]
            if positive:
                return max(positive)
    return None


def read_gguf_metadata(path: str | Path) -> GgufMetadata:
    file_path = Path(path)
    with file_path.open("rb") as handle:
        magic = handle.read(4)
        if magic != GGUF_MAGIC:
            raise GgufMetadataError(f"{file_path.name} is not a GGUF file")
        version = _read_u32(handle)
        if version not in {1, 2, 3}:
            raise GgufMetadataError(f"unsupported GGUF version {version}")
        tensor_count = _read_u64(handle) if version >= 2 else _read_u32(handle)
        kv_count = _read_u64(handle) if version >= 2 else _read_u32(handle)
        if tensor_count > 10_000_000 or kv_count > 100_000:
            raise GgufMetadataError("GGUF header counts are implausible")
        raw: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_string(handle)
            value_type = _read_u32(handle)
            raw[key] = _read_value(handle, value_type)

    architecture = str(raw.get("general.architecture") or "").strip() or "unknown"
    prefix = architecture if architecture != "unknown" else ""
    n_layer = _positive(raw, f"{prefix}.block_count", "llama.block_count")
    n_head = _positive(raw, f"{prefix}.attention.head_count", "llama.attention.head_count")
    n_head_kv = _positive(
        raw,
        f"{prefix}.attention.head_count_kv",
        "llama.attention.head_count_kv",
    )
    n_embd = _positive(raw, f"{prefix}.embedding_length", "llama.embedding_length")
    n_expert = _positive(
        raw,
        f"{prefix}.expert_count",
        f"{prefix}.expert.count",
        "llama.expert_count",
    )
    n_expert_used = _positive(
        raw,
        f"{prefix}.expert_used_count",
        f"{prefix}.expert.used_count",
        "llama.expert_used_count",
    )
    file_type = raw.get("general.file_type")
    quantization = FILE_TYPE_NAMES.get(int(file_type)) if isinstance(file_type, int) else None
    chat_template = raw.get("tokenizer.chat_template")
    if not isinstance(chat_template, str) or not chat_template.strip():
        chat_template = None
    bos = raw.get("tokenizer.ggml.bos_token_id")
    eos = raw.get("tokenizer.ggml.eos_token_id")
    tokens = raw.get("tokenizer.ggml.tokens")
    bos_token = tokens[bos] if isinstance(tokens, list) and isinstance(bos, int) and 0 <= bos < len(tokens) else None
    eos_token = tokens[eos] if isinstance(tokens, list) and isinstance(eos, int) and 0 <= eos < len(tokens) else None
    eot = raw.get("tokenizer.ggml.eot_token_id")
    stops: list[str] = []
    for token_id in (eos, eot):
        if isinstance(tokens, list) and isinstance(token_id, int) and 0 <= token_id < len(tokens):
            token = tokens[token_id]
            if isinstance(token, str) and token and token not in stops:
                stops.append(token)
    return GgufMetadata(
        architecture=architecture,
        quantization=quantization,
        n_layer=n_layer,
        n_head=n_head,
        n_head_kv=n_head_kv,
        n_embd=n_embd,
        n_expert=n_expert,
        n_expert_used=n_expert_used,
        context_length=_positive(raw, f"{prefix}.context_length", "llama.context_length"),
        vocab_size=len(raw["tokenizer.ggml.tokens"])
        if isinstance(raw.get("tokenizer.ggml.tokens"), list)
        else None,
        parameter_count=_positive(raw, "general.parameter_count"),
        chat_template=chat_template,
        bos_token=bos_token if isinstance(bos_token, str) else None,
        eos_token=eos_token if isinstance(eos_token, str) else None,
        stop_tokens=tuple(stops),
        raw=raw,
    )


def try_read_gguf_metadata(path: str | Path) -> GgufMetadata | None:
    try:
        return read_gguf_metadata(path)
    except (OSError, GgufMetadataError, struct.error, IndexError):
        return None


def _read_gguf_shard_layer_sizes(path: Path, n_layer: int) -> tuple[list[int], list[int]] | None:
    try:
        with Path(path).open("rb") as handle:
            if handle.read(4) != GGUF_MAGIC or _read_u32(handle) not in (2, 3):
                return None
            count, kv_count = _read_u64(handle), _read_u64(handle)
            if not 0 < count < 1_000_000 or kv_count > 100_000:
                return None
            alignment = 32
            for _ in range(kv_count):
                key = _read_string(handle)
                value = _read_value(handle, _read_u32(handle))
                if key == "general.alignment":
                    alignment = value
            if type(alignment) is not int or alignment <= 0 or alignment > 1024**2:
                return None
            tensors = []
            for _ in range(count):
                name = _read_string(handle)
                dims = _read_u32(handle)
                if not 0 < dims <= 4:
                    return None
                for _ in range(dims):
                    _read_u64(handle)
                _read_u32(handle)  # Quant type; byte spans already include quant overhead.
                tensors.append((_read_u64(handle), name))
            start = (handle.tell() + alignment - 1) // alignment * alignment
            data_size = Path(path).stat().st_size - start
        tensors.sort()
        layers, experts = [0] * n_layer, [0] * n_layer
        for index, (offset, name) in enumerate(tensors):
            end = tensors[index + 1][0] if index + 1 < len(tensors) else data_size
            if offset < 0 or end <= offset or end > data_size:
                return None
            match = re.match(r"blk\.(\d+)\.", name)
            if match:
                layer = int(match[1])
                if layer >= n_layer:
                    return None
                layers[layer] += end - offset
                if re.search(r"ffn_(gate|up|down).*_exps", name):
                    experts[layer] += end - offset
        return layers, experts
    except (OSError, GgufMetadataError, struct.error, IndexError, TypeError):
        return None


def read_gguf_layer_sizes(path: str | Path, n_layer: int) -> tuple[list[int], list[int]] | None:
    """Sum tensor byte spans across all shards without loading weight data."""
    try:
        shards = gguf_split_files(path)
    except GgufMetadataError:
        return None
    layers, experts = [0] * n_layer, [0] * n_layer
    for shard in shards:
        sizes = _read_gguf_shard_layer_sizes(shard, n_layer)
        if sizes is None:
            return None
        for i in range(n_layer):
            layers[i] += sizes[0][i]
            experts[i] += sizes[1][i]
    return (layers, experts) if all(layers) else None
