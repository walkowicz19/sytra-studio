# MoE inference on a small GPU

Sytra 1.2.5 can plan **llama.cpp CPU/GPU hybrid inference** for supported local GGUF models. It can keep routed experts in system RAM and put more of the remaining transformer blocks on the GPU. This is inference offload; it does not enable out-of-core MoE fine-tuning.

The planner reads the installed `llama-server --help` and actual GGUF tensor byte spans. Auto selects CPU expert placement only when `--cpu-moe` is supported, all expert weights fit the RAM budget, and that placement fits more transformer blocks on the GPU. It preserves the model's routing and selected experts. [llama.cpp server options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).

## Hardware and model choices

These are starting points to **preflight**, not measured throughput or fit guarantees. Context length, quantization, runtime buffers, CPU bandwidth, and other applications all matter. Budgets are in MiB and should be lower than physically available memory.

| GPU / system RAM | Useful starting point | Expectation |
| --- | --- | --- |
| 4 GB / 16 GB | A small, explicitly selected 4-bit MoE GGUF; start with 2k context | Partial GPU blocks or CPU experts; CPU speed matters |
| 6–8 GB / 16–32 GB | A roughly 7B-total-parameter MoE in 4-bit GGUF | More GPU residency is possible; preflight the exact file |
| 8–12 GB / 32+ GB | A larger MoE GGUF with enough RAM for its total quantized weights | CPU experts can make inference possible; it may remain bandwidth-bound |
| 12 GB / 16 GB (the development machine) | Small MoE first; inspect the remaining RAM budget carefully | A large model's experts may exceed RAM even when its active parameter count looks small |

For scale, [OLMoE-1B-7B](https://huggingface.co/allenai/OLMoE-1B-7B-0924) has about 7B total parameters and about 1B active. [Qwen3-30B-A3B GGUF](https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF) is a larger option to evaluate on systems with more RAM. Active parameter count reduces compute; it does not remove inactive weights from the model's storage requirement. Choose an instruction-tuned checkpoint for chat and a GGUF converter/runtime supporting that exact architecture. These examples are not additions to Sytra's pinned download catalog.

## Preflight before serving

Point `SYTRA_LLAMA_SERVER` at a compatible installed server if automatic discovery does not find it. From the repository root, using an environment with the Sytra runner installed:

```powershell
python runner/scripts/serve_model.py --model "D:/models/small-moe-Q4_K_M.gguf" --backend llama_cpp --context 2048 --vram-limit 6144 --ram-limit 12288 --moe-expert-offload auto --dry-run
```

Inspect `compatible`, `llama_offload`, `command`, and `reasons`. In particular:

- `cpu_moe: true` means the command contains `--cpu-moe`.
- `peak_vram_mb` includes KV cache and GPU runtime reserve before assigning weights.
- `peak_ram_mb` includes host weights, CPU KV if requested, and RAM reserve.
- An insufficient-memory plan has no launch command.
- `--ngl` overrides are re-estimated against both budgets; forcing more layers does not bypass the memory check.

Remove `--dry-run` to start the local server. Use `--moe-expert-offload cpu` to require CPU experts, or `off` for conventional layer offload. An explicit unsupported request fails with an explanation. The selective expert path currently needs **single-file GGUF with readable tensor metadata**. Sytra does not infer expert byte sizes from model names or active-parameter ratios.

Use `--cpu-kv-cache` only when the installed runtime supports CPU KV offload. Shorter context is an explicit user choice; Sytra never silently shortens it to claim a fit. Quantized KV settings are budgeted as F16 when the corresponding runtime flags cannot be verified.

## Fine-tuning is a separate memory problem

Fine-tuning requires a working CUDA/Unsloth runtime and architecture support. A large MoE that can generate with CPU experts is not thereby trainable on the same GPU. Total weights, activations, LoRA parameters, gradients, and optimizer state still need a supported placement strategy.

For a supported model that fits, explicitly select QLoRA/4-bit and start with the Safe profile. It uses a micro-batch of one and increases gradient accumulation to preserve the requested effective batch. Rank, context, steps, and dataset are unchanged. No experts are pruned and no router losses are disabled by the planner.

Sytra's retired Python pager is not restored. Native expert paging, architectural kernels, and large-model throughput require their existing verification gates. This release does not claim a minimum tokens/sec or a validated large-MoE training configuration.
