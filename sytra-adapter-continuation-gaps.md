# Sytra Studio — Adapter Continuation & Post-Training Gaps

**Status:** Known issues discovered during Kairos Sotos v12→v13 continued training (Aug 2026).  
**Purpose:** Track what Sytra UI and MCP need so post-training from an existing LoRA adapter is first-class, not a custom-script workaround.

---

## Summary

Sytra works well for **fresh QLoRA SFT** from a catalog base model. It does **not** yet expose a reliable **continue-from-adapter** or **post-train-on-new-data** flow in MCP or UI. The gap caused a silent failure: training looked configured to resume v12, but actually started a **fresh LoRA on base Qwen3-8B**, wasting GPU time and producing a weaker adapter.

**Workaround in this repo:** `scripts/continue_sotos_adapter.py` + `runs/kairos-sotos-v12v13-run.yaml` (with `model` set to the adapter checkpoint path).

---

## What we tried (Kairos Sotos v12→v13)

| Intent | Config / action | Actual behavior |
|---|---|---|
| Continue v12 cp400 on v13 dataset | `model: Qwen/Qwen3-8B` + `output.resume_from: …/checkpoint-400` | **Fresh LoRA** from base; `global_step` started at 0; epoch ~1.4 at step 62 (not ~9+) |
| Load adapter via MCP | `model: D:\…\checkpoint-400` in `start_train` | **Rejected:** `Model '…' not found in catalog` |
| Linear LoRA merge v12+v13 | `scripts/merge_lora_adapters.py` | All merge weights **below both parents** on hybrid eval |
| Custom Unsloth script | `continue_sotos_adapter.py` | **Correct:** loads PeftModel from adapter path, then SFT |

---

## Gap 1 — `output.resume_from` is not “load adapter weights”

### Observed

`runs/kairos-sotos-v12v13-run.yaml` used:

```yaml
model: "Qwen/Qwen3-8B"
output:
  adapter_path: "D:\\local-models\\runs\\kairos-sotos-9b-v12v13"
  resume_from: "D:\\local-models\\runs\\kairos-sotos-9b-v12\\checkpoint-400"
```

Sytra MCP accepted this and started a run. Checkpoints showed `global_step: 100`, `epoch: 2.27` — consistent with **new training**, not continuation from step 400.

### Expected (Unsloth / PEFT semantics)

| Concept | Meaning |
|---|---|
| **`resume_from_checkpoint`** | Same output dir: restore optimizer, scheduler, **and** step counter (`trainer_state.json`). |
| **Continue from adapter** | Load **LoRA weights** from another checkpoint, **new** output dir, **new** step counter, optionally new dataset/LR. |

These are different workflows. YAML field `output.resume_from` reads like the second but behaves like (or fails to wire to) the first — and in the Sytra runner path used by MCP, it may not map to `resume_from_checkpoint` at all.

### Fix later (Sytra)

- [ ] Rename or split config fields: `resume_from_checkpoint` vs `init_adapter` / `base_adapter_path`.
- [ ] Document in run.yaml contract and MCP `start_train` schema.
- [ ] UI: separate **“Resume run”** vs **“Post-train from adapter”** with clear labels.
- [ ] Fail fast if `resume_from` is set but `model` is a base catalog ID (warn: adapter weights will **not** load).

---

## Gap 2 — MCP `start_train` rejects local adapter paths

### Observed

```json
{
  "model": "D:\\local-models\\runs\\kairos-sotos-9b-v12\\checkpoint-400",
  "train_mode": "sft",
  ...
}
```

Response: **`Model '…' not found in catalog`**.

The underlying Unsloth CLI **does** support adapter directories (`adapter_config.json` present → load via `FastLanguageModel.from_pretrained`). MCP catalog validation blocks this before the runner runs.

### Fix later (Sytra)

- [ ] Allow `model` to be a **local directory** when it contains `adapter_config.json` + `adapter_model.safetensors`.
- [ ] Optional explicit field: `init_adapter: "<path>"` with `model` remaining the base HF id (for provenance).
- [ ] `list_catalog` or `plan_train` should show “local adapter” as a valid starting point.
- [ ] Validate adapter/base compatibility (rank, targets, quant) before spawn.

---

## Gap 3 — No post-training workflow in UI

### Missing UX

Users need a repeatable flow:

1. Pick **production adapter** (e.g. v12 cp400).
2. Pick **new dataset** (e.g. v13 JSONL).
3. Set **gentler LR** and **step budget** (post-train ≠ from-scratch).
4. Run → benchmark → promote to production → export GGUF.

Today this is manual: edit YAML, bypass MCP, run Python script, poll filesystem, run external benchmark script.

### Fix later (Sytra)

- [ ] **Post-train wizard:** source adapter + dataset + hyperparams preset (“continued SFT”).
- [ ] Show **adapter fingerprint** after load (base model, rank, targets, trainable params).
- [ ] **Sanity check** after step 0 / cp100: compare loss or optional eval hook vs source adapter.
- [ ] Link to export / merge docs (`export_guide`) from completed post-train run.

---

## Gap 4 — MCP merge tools ≠ local PEFT adapter merge

### Observed

`merge_check` / `start_merge` target **catalog HF models**, not local QLoRA checkpoints. Linear merge of two local adapters worked in-repo (`merge_lora_adapters.py`) but **all blends underperformed** both parents — merge is not a substitute for continued training.

### Fix later (Sytra)

- [ ] Local **adapter merge** op (same rank/targets) with weight slider and compat check.
- [ ] Or document clearly that merge MCP is for catalog models only; post-train uses `init_adapter`.

---

## Gap 5 — Config field naming inconsistency

### Observed

- YAML uses `train.gradient_accumulation_steps`; Sytra runner reads `optim.grad_accumulation_steps`.
- `output.resume_from` vs Unsloth’s `resume_from_checkpoint`.

### Fix later (Sytra)

- [ ] Accept aliases in config normalizer (`gradient_accumulation_steps` → `grad_accumulation_steps`).
- [ ] JSON Schema for MCP `start_train` with descriptions for every field.

---

## Correct continuation pattern (reference)

Until Sytra supports this natively:

```python
# 1. model path = adapter checkpoint (not base model id)
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=str(adapter_path),
    max_seq_length=2048,
    load_in_4bit=True,
)

# 2. Same LoRA hyperparams → Unsloth skips re-init if already PeftModel
model = FastLanguageModel.get_peft_model(model, r=16, target_modules=[...], ...)

# 3. New output dir, new max_steps, lower LR
trainer.train()
```

Repo entrypoint: `scripts/continue_sotos_adapter.py`  
Run config: `runs/kairos-sotos-v12v13-run.yaml` (`model` = v12 cp400 path)

### Verification checklist

After cp100:

| Signal | Fresh LoRA (bad) | Continued from v12 (good) |
|---|---|---|
| Held-out benchmark (hybrid eval) | ~60–62 | ~68–72 (near v12 ~71.8) |
| Early loss | ~2.1–2.5 | Often lower if weights retained |
| Trainable params | ~15.3M | ~15.3M (same architecture) |

---

## Proposed MCP / UI additions (backlog)

| Priority | Item | Notes |
|---|---|---|
| P0 | `init_adapter` + catalog bypass for local paths | Unblocks MCP post-train |
| P0 | Fail-fast when `resume_from` misused with base `model` | Prevent silent fresh LoRA |
| P1 | Post-train preset in UI (adapter + dataset + low LR) | Kairos-style iteration |
| P1 | Adapter fingerprint in `get_run` telemetry | base, r, targets, trainable count |
| P2 | Optional cp100 eval hook | Regression vs source adapter |
| P2 | Local adapter linear merge with compat gate | Only when ranks/targets match |

---

## Related files (this repo)

| Path | Role |
|---|---|
| `docs/sytra-adapter-continuation-gaps.md` | This document |
| `scripts/continue_sotos_adapter.py` | Continuation training script |
| `scripts/run_v12v13_continue.ps1` | Launcher |
| `runs/kairos-sotos-v12v13-run.yaml` | Fixed run config |
| `datasets/kairos_sotos_dataset_v12v13_continue.jsonl` | v13 content + hybrid prompt |
| `scripts/merge_lora_adapters.py` | Linear merge (experimental; poor results here) |

---

## Current Kairos run (after fix)

- **Source adapter:** `runs/kairos-sotos-9b-v12/checkpoint-400` (production, 71.79 held-out)
- **Dataset:** `kairos_sotos_dataset_v12v13_continue.jsonl` (352 samples)
- **Output:** `runs/kairos-sotos-9b-v12v13-cont`
- **Steps:** 300, LR 1.5e-5, saves every 100
- **Success criteria:** Beat v12 on hybrid eval without dropping CWE recall
