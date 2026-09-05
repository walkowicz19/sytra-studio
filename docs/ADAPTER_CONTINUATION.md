# Continue an adapter or resume a run

In the UI, choose **Post-train from an existing adapter** in guided mode, or choose **Starting point** in the advanced Fine-Tune form. Select the adapter directory, its matching base, new data, and a separate output path. Saved adapter structure is inherited. The optional continued-SFT preset is an explicit choice, not an automatic reduction in the training budget.

MCP `start_train` accepts:

```json
{
  "config": {
    "model": "Qwen/Qwen3-8B",
    "init_adapter": "D:/models/source/checkpoint-400",
    "train_mode": "sft",
    "data": {
      "source": "local",
      "local": {
        "path": "D:/datasets/new-data.jsonl",
        "format": "jsonl",
        "mapping": {"prompt": "prompt", "completion": "completion"}
      }
    },
    "adapter": {"type": "qlora", "quant_bits": 4},
    "optim": {"learning_rate": 0.000015, "grad_accumulation_steps": 8},
    "train": {"max_steps": 300, "batch_size": 1, "max_seq_len": 2048, "packing": "auto"},
    "performance": {"mode": "safe"},
    "output": {"adapter_path": "D:/models/continued-run"}
  }
}
```

The adapter must contain non-empty `adapter_model.safetensors` and valid `adapter_config.json`. Its declared base must match `model`; MCP/UI continue to require a catalog entry for that base so resource checks remain active. Passing the adapter directory as `model` is equivalent to specifying `init_adapter` with its base.

For full resumption, omit `init_adapter` and set:

```yaml
output:
  adapter_path: D:/models/interrupted-run
  resume_from_checkpoint: D:/models/interrupted-run/checkpoint-400
train:
  max_steps: 700
```

Here `max_steps: 700` means a total target of 700 optimizer steps, continuing from 400. Full resumption requires `trainer_state.json`, `optimizer.pt`, `scheduler.pt`, and `rng_state.pth` as well as adapter weights. `resume_from` is accepted as a deprecated full-resume alias; it never means weights-only initialization. Use the same dataset and compatible runtime for full resumption. Weights-only continuation intentionally starts at step zero, so a zero step counter alone is not evidence of fresh LoRA initialization.

Check `get_run.provenance.adapter_source` for source path, base, rank, targets, and SHA-256 fingerprint. `training_plan` records the resolved execution settings. Assess quality on a held-out dataset before promoting the new adapter; matching source structure or initial loss is not an evaluation result. Call `export_guide` after completion for the existing merge-to-base/GGUF export workflow.

Gradient accumulation accepts canonical `optim.grad_accumulation_steps`, `optim.gradient_accumulation_steps`, and the legacy `train.gradient_accumulation_steps`. Conflicting values fail rather than choosing one silently.

Local adapters can also be materialized with their bases before an existing model merge. This is full model-weight arithmetic, not linear blending of LoRA A/B factors, and it is not a substitute for continuing training.
