# Sytra Studio — Fine-Tuning & Merge Performance Implementation Plan

## Goal

Improve Sytra Studio fine-tuning and model-merge throughput for dense and MoE models without intentionally reducing training quality, changing dataset semantics, lowering training steps, or weakening merge fidelity.

The optimization strategy should focus on:

- eliminating avoidable CPU and disk bottlenecks;
- using GPU acceleration when hardware supports it;
- improving sequence utilization;
- using current Unsloth performance features correctly;
- adapting settings to actual hardware instead of forcing conservative defaults;
- improving MoE routing and expert-memory behavior;
- measuring real throughput so Sytra can automatically choose better execution plans;
- keeping low-memory and safe modes available for constrained systems.

Sytra should remain easy to use: most users should select **Auto**, while advanced users may override individual performance settings.

---

# 1. Current State

Sytra already has a strong performance foundation.

Current training backend:

- Unsloth `FastLanguageModel`
- QLoRA / 4-bit loading
- PEFT / LoRA
- Unsloth gradient checkpointing
- SFT
- DPO
- ORPO
- CPO
- TRL integration
- VRAM-aware batch reductions
- telemetry
- CUDA validation

Relevant files:

```text
runner/sytra_runner/backends/unsloth_sft.py
runner/sytra_runner/config.py
runner/sytra_runner/model_planner.py
runner/sytra_runner/memory_hierarchy.py
```

Current merge backend:

```text
runner/sytra_runner/merge.py
```

Current merge execution is intentionally conservative:

```text
--lazy-unpickle
--low-cpu-memory
--out-shard-size 1B
```

The current LoRA materialization path also loads the base model on CPU:

```python
device_map="cpu"
```

This minimizes memory pressure, but can cause major performance loss on machines with usable CUDA hardware.

---

# 2. Design Principles

All performance work must follow these principles.

## 2.1 Preserve model quality

Performance optimizations must not automatically:

- reduce `max_steps`;
- reduce dataset size;
- remove examples;
- lower epochs;
- alter labels;
- alter prompt/completion semantics;
- change optimizer behavior unless explicitly configured;
- reduce LoRA rank merely for speed;
- quantize final merged models without explicit user selection;
- prune experts;
- skip expert computation required by the model;
- perform approximate merge math where exact merge math is expected.

Allowed optimizations include:

- sequence packing;
- faster kernels;
- better batching;
- better data loading;
- CUDA acceleration;
- asynchronous operations;
- memory-aware scheduling;
- improved tensor streaming;
- expert routing optimizations;
- cache reuse;
- larger sequential I/O operations;
- avoiding redundant materialization.

---

## 2.2 Auto-first UX

Default:

```text
Performance Mode: Auto
```

Optional modes:

```text
Auto
Safe
Fast
Custom
```

Users should not need to understand CUDA streams, pinned memory, MergeKit flags, packing, or expert paging.

---

## 2.3 Reproducibility

Every run must record:

```text
Sytra version
Python version
Torch version
Transformers version
TRL version
Unsloth version
PEFT version
bitsandbytes version
CUDA version
GPU model
VRAM
RAM
CPU
performance profile
resolved training plan
resolved merge plan
```

Do not silently update the ML stack during execution.

---

# 3. Target Architecture

Introduce a centralized performance planning layer.

Suggested structure:

```text
runner/sytra_runner/performance/
├── __init__.py
├── hardware.py
├── planner.py
├── training_plan.py
├── merge_plan.py
├── benchmark.py
├── disk.py
├── telemetry.py
└── moe.py
```

Conceptual architecture:

```text
Hardware Detection
       │
       ▼
PerformancePlanner
       │
       ├───────────────┐
       ▼               ▼
 TrainingPlan       MergePlan
       │               │
       ▼               ▼
 Unsloth / TRL      MergeKit
       │               │
       ▼               ▼
 Runtime Metrics / Telemetry
       │
       ▼
 Optional AutoTune Feedback
```

---

# 4. Phase 1 — Hardware Detection

## Objective

Create one reliable source of truth for hardware capabilities.

## New file

```text
runner/sytra_runner/performance/hardware.py
```

## Detect

### CPU

```text
logical cores
physical cores when available
architecture
```

### RAM

```text
total RAM
available RAM
```

### NVIDIA GPU

```text
CUDA available
GPU name
compute capability
total VRAM
free VRAM
BF16 support
FP16 support
```

### Storage

Classify output/model storage where practical:

```text
HDD
SATA SSD
NVMe
unknown
network/removable when detectable
```

## Suggested structure

```python
@dataclass
class HardwareProfile:
    os_name: str
    cpu_logical_cores: int
    cpu_physical_cores: int | None
    ram_total_gb: float
    ram_available_gb: float

    cuda_available: bool
    gpu_name: str | None
    compute_capability: tuple[int, int] | None
    vram_total_gb: float
    vram_free_gb: float
    bf16_supported: bool

    storage_kind: str
```

## Acceptance criteria

- works on Windows;
- works on Linux;
- does not crash if CUDA is absent;
- uses safe fallbacks if storage type cannot be detected;
- produces telemetry event:

```text
hardware_profile
```

---

# 5. Phase 2 — Performance Profiles

## Objective

Replace hardcoded conservative behavior with a resolved execution plan.

## New files

```text
runner/sytra_runner/performance/planner.py
runner/sytra_runner/performance/training_plan.py
runner/sytra_runner/performance/merge_plan.py
```

## Modes

### Auto

Automatically choose the fastest configuration while retaining reasonable system headroom.

Suggested limits:

```text
VRAM target <= 90–92%
RAM target <= 80–85%
leave at least 1–2 CPU cores available
```

### Safe

Equivalent to current conservative behavior.

Priorities:

```text
system responsiveness
low RAM
low VRAM
minimal OOM risk
```

### Fast

Priorities:

```text
maximum practical throughput
CUDA preferred
higher CPU utilization
larger buffers
larger shards
```

### Custom

Expose advanced settings.

---

# 6. Phase 3 — Fix Fine-Tuning Throughput Measurement

## Problem

Current tokens/sec telemetry estimates throughput using a fixed sequence length assumption.

A value such as:

```text
batch × 1024 tokens
```

does not represent real token throughput.

## Objective

Measure actual processed tokens.

## Modify

```text
runner/sytra_runner/backends/unsloth_sft.py
```

## Track

```text
non-padding input tokens
completion tokens
tokens per optimizer step
elapsed time
```

## New metrics

```text
tokens_per_second
samples_per_second
step_time_ms
peak_vram_mb
gpu_memory_allocated_mb
gpu_memory_reserved_mb
```

If practical:

```text
padding_ratio
effective_tokens_per_batch
```

## Acceptance criteria

Telemetry must report actual token throughput rather than an assumed fixed sequence length.

---

# 7. Phase 4 — Automatic Sequence Packing

## Problem

Current SFT configuration defaults to:

```python
packing=False
```

This may waste substantial GPU compute on padding for short examples.

## Objective

Automatically enable packing when it improves utilization.

## Modify

```text
runner/sytra_runner/backends/unsloth_sft.py
```

and preferably move decision logic into:

```text
runner/sytra_runner/performance/training_plan.py
```

## Dataset sampling

Before training, inspect approximately:

```text
128–512 examples
```

Estimate:

```text
median token length
P90 token length
mean token length
padding ratio
```

## Suggested Auto rule

Enable packing when:

```text
median_tokens < 60% max_seq_length
```

or:

```text
estimated_padding_ratio >= 25%
```

unless the training mode/model format makes packing unsafe.

## Explicit override

Config:

```yaml
train:
  packing: auto
```

Accepted values:

```text
auto
true
false
```

## Telemetry

```text
packing_decision
packing_estimated_padding_saved
```

## Acceptance criteria

- `false` still disables packing;
- `true` forces packing;
- `auto` chooses based on sampled token lengths;
- output semantics and completion-only loss behavior remain correct.

---

# 8. Phase 5 — Hardware-Aware DataLoader

## Problem

Sytra currently forces:

```text
dataloader_num_workers = 0
dataloader_pin_memory = false
```

This protects low-RAM Windows systems but unnecessarily throttles stronger machines.

## Objective

Resolve DataLoader settings dynamically.

## Suggested Auto policy

### Windows + <= 16 GB RAM

```text
workers = 0
pin_memory = false
persistent_workers = false
```

### <= 16 GB RAM

```text
workers = 1
pin_memory = CUDA available
```

### 16–32 GB RAM

```text
workers = min(2, physical_cores / 4)
pin_memory = true
prefetch_factor = 2
persistent_workers = workers > 0
```

### > 32 GB RAM

```text
workers = min(4, physical_cores / 4)
pin_memory = true
prefetch_factor = 2–4
persistent_workers = true
```

## Custom overrides

```yaml
performance:
  dataloader_workers: auto
  pin_memory: auto
  prefetch_factor: auto
```

## Acceptance criteria

The existing Windows low-memory freeze protection must remain available through the Safe profile.

---

# 9. Phase 6 — Adaptive Gradient Checkpointing

## Current behavior

Sytra always uses:

```python
use_gradient_checkpointing="unsloth"
```

This is a sensible low-VRAM default.

## Objective

Keep it as the default, but make the planner capable of benchmarking alternatives on high-VRAM systems.

## Modes

```text
unsloth
standard
off
auto
```

## Auto default

For first implementation:

```text
<= 24 GB VRAM:
    unsloth
> 24 GB VRAM:
    unsloth unless AutoTune proves another mode faster
```

Do not disable checkpointing merely because VRAM exists.

Performance must be measured.

---

# 10. Phase 7 — Fine-Tuning AutoTune

## Objective

Allow Sytra to benchmark several safe execution configurations before a long run.

## New file

```text
runner/sytra_runner/performance/benchmark.py
```

## AutoTune process

Use a small warmup/benchmark window.

Example:

```text
5 warmup batches
10 measured batches
```

Candidate plans may vary:

```text
micro batch
gradient accumulation
packing
checkpointing mode
DataLoader workers
pin_memory
```

Do NOT vary:

```text
learning rate
optimizer
dataset
loss
LoRA rank
LoRA alpha
training steps
seed
```

unless the user explicitly requests such tuning.

## Selection

Choose highest measured:

```text
effective_tokens_per_second
```

subject to:

```text
peak VRAM < configured safety threshold
no OOM
no numerical failure
acceptable RAM use
```

## Cache

Cache benchmark results by:

```text
GPU
model architecture
model parameter range
quantization
sequence length
training mode
```

Avoid benchmarking every identical run.

## UI

```text
AutoTune Performance

Testing optimal execution settings...

Candidate 1: 3,250 tok/s
Candidate 2: 4,810 tok/s
Candidate 3: OOM

Selected: Candidate 2
```

---

# 11. Phase 8 — MergeKit GPU Acceleration

## Problem

Sytra currently invokes MergeKit without CUDA acceleration.

## Objective

Use `--cuda` when supported and appropriate.

## Modify

```text
runner/sytra_runner/merge.py
```

## Replace

Current static behavior:

```python
def mergekit_memory_flags():
    return [
        "--lazy-unpickle",
        "--low-cpu-memory",
        "--out-shard-size",
        "1B",
    ]
```

with plan-driven behavior.

Example:

```python
def mergekit_runtime_flags(plan: MergePlan) -> list[str]:
    flags = ["--lazy-unpickle"]

    if plan.cuda:
        flags.append("--cuda")

    if plan.low_cpu_memory:
        flags.append("--low-cpu-memory")

    flags += [
        "--out-shard-size",
        plan.out_shard_size,
    ]

    return flags
```

## Auto rules

### NVIDIA GPU >= 8 GB VRAM

Prefer:

```text
--cuda
```

when compatible with selected merge method/runtime.

### RAM pressure

Only use:

```text
--low-cpu-memory
```

when predicted RAM use warrants it.

It must no longer be universally forced.

## Acceptance criteria

- Safe profile preserves current low-memory execution;
- Auto profile can choose CUDA;
- CPU-only systems still work;
- CUDA failure may optionally retry with safe CPU path after clearly reporting the fallback.

---

# 12. Phase 9 — GPU-Aware LoRA Materialization

## Problem

Current LoRA pre-merge path uses:

```python
device_map="cpu"
```

This can create a major bottleneck.

## Objective

Use the fastest safe device.

## Modify

```text
runner/sytra_runner/merge.py
```

## Planner values

```text
cpu
cuda
auto
```

## Auto rule

If sufficient free VRAM exists:

```text
cuda
```

otherwise:

```text
cpu
```

Possible implementation:

```python
device_map = {"": 0} if plan.adapter_materialization_device == "cuda" else "cpu"
```

## Safety

Estimate base-model memory before selecting CUDA.

Never trigger an avoidable OOM merely to attempt GPU merging.

---

# 13. Phase 10 — Reduce Temporary LoRA Merge I/O

## Problem

Current adapter flow effectively performs:

```text
load base
→ merge adapter
→ write complete temporary model
→ MergeKit reads temporary model
→ merge
→ write final model
```

For large models this creates tens of gigabytes of redundant I/O.

## Short-term optimization

Reuse materialized adapter models by deterministic cache key.

Key should include:

```text
base model revision/hash
adapter hash
dtype
Sytra runtime version
```

Avoid repeating materialization between identical runs.

## Long-term optimization

Create streaming adapter materialization.

Target architecture:

```text
base tensor
   +
LoRA A
   +
LoRA B
   ↓
materialized tensor
   ↓
merge execution graph
```

Avoid writing the full intermediate checkpoint.

## Possible implementation approaches

Research:

```text
MergeKit loader extension
custom tensor loader
lazy tensor wrapper
temporary tensor cache by shard
```

This phase should be treated as experimental until validated against exact PEFT output.

---

# 14. Phase 11 — Adaptive Merge Shard Size

## Problem

Sytra currently forces:

```text
1B
```

output shards.

This is conservative but creates unnecessary filesystem operations on fast disks.

## Objective

Choose shard size based on hardware.

## Suggested Auto policy

### Low RAM / HDD

```text
1B
```

### SATA SSD

```text
2B
```

### NVMe

```text
4B
```

### High RAM + NVMe / workstation

```text
4B–5B
```

## Config

```yaml
performance:
  merge_shard_size: auto
```

## Acceptance criteria

Final model tensor values must be identical apart from normal serialization/layout differences.

---

# 15. Phase 12 — CPU Thread Planner

## Problem

Current safety logic caps CPU use aggressively.

This is useful for desktop responsiveness, but can heavily throttle workstations.

## Objective

Move thread control into the performance planner.

## Suggested behavior

### Safe

```text
2–4 threads
```

### Auto

```text
approximately 50–75% of useful physical cores
leave 1–2 physical cores free
```

### Fast

```text
physical cores - 1
```

with an upper safety cap if library oversubscription becomes a problem.

Set consistently:

```text
OMP_NUM_THREADS
MKL_NUM_THREADS
OPENBLAS_NUM_THREADS
VECLIB_MAXIMUM_THREADS
NUMEXPR_NUM_THREADS
torch.set_num_threads
torch.set_num_interop_threads
```

Avoid nested oversubscription.

---

# 16. Phase 13 — MoE Detection

## Objective

Detect MoE models and select an MoE-aware execution path.

## New file

```text
runner/sytra_runner/performance/moe.py
```

## Detect common metadata

```text
num_experts
num_local_experts
num_experts_per_tok
num_selected_experts
moe_intermediate_size
router_aux_loss_coef
model_type
architectures
```

## Output

```python
@dataclass
class MoeProfile:
    is_moe: bool
    num_experts: int | None
    experts_per_token: int | None
    architecture: str | None
    optimized_backend_supported: bool
```

---

# 17. Phase 14 — MoE Training Optimization

## Objective

Prefer optimized Unsloth/model-native MoE paths rather than adding generic Python expert-routing logic.

## Requirements

When current Unsloth supports an architecture-specific MoE optimization:

```text
use it
```

Do not replace optimized model kernels with slower generic routing.

## Planner should control

```text
expert memory strategy
expert prefetch
CPU offload when unavoidable
router optimization support
packing compatibility
gradient checkpointing
```

## Important

MoE performance optimization must not:

```text
reduce active experts
change top-k
disable router losses
prune experts
modify routing probability semantics
```

unless explicitly selected as a model modification operation.

---

# 18. Phase 15 — Expert Paging

Sytra already contains:

```text
runner/sytra_runner/backends/expert_pager.py
runner/sytra_runner/backends/moe_inference.py
```

Expand this concept for training only when necessary.

## Goal

Allow models whose total expert weights exceed VRAM to retain active working sets efficiently.

Potential strategy:

```text
GPU resident shared layers
GPU resident hot experts
CPU pinned cold experts
asynchronous expert prefetch
LRU expert cache
```

## Metrics

```text
expert_cache_hit_rate
expert_swap_count
expert_transfer_bytes
router_distribution
expert_load_balance
```

## Important

Do not implement expert paging before measuring whether native Unsloth/model kernels already handle the target architecture efficiently.

---

# 19. Phase 16 — Asynchronous Operations

Where supported and safe, investigate:

```text
async checkpoint writes
background serialization
prefetch next shard
double-buffered CPU→GPU transfers
non-blocking pinned-memory copies
```

Do not allow asynchronous operations to make completion reporting inaccurate.

A run may only be marked complete once all required model files are safely persisted.

---

# 20. Phase 17 — Runtime Versioning

## Problem

Sytra performance depends heavily on compatible versions of:

```text
Torch
CUDA
Transformers
TRL
Unsloth
PEFT
bitsandbytes
datasets
accelerate
MergeKit
```

## Objective

Create a tested Sytra ML Runtime matrix.

Example:

```text
Sytra ML Runtime 1
Sytra ML Runtime 2
```

Each runtime defines pinned/compatible version ranges.

## Suggested files

```text
runner/runtime/
├── runtime-v1.lock
├── runtime-v2.lock
└── compatibility.json
```

## Requirements

- no silent dependency upgrades during a run;
- runtime version included in provenance;
- migrations tested before release.

---

# 21. Phase 18 — Configuration Schema

Extend Sytra configuration.

Example:

```yaml
performance:
  mode: auto

  autotune: true

  packing: auto

  dataloader_workers: auto
  pin_memory: auto
  prefetch_factor: auto

  gradient_checkpointing: auto

  merge_cuda: auto
  merge_low_cpu_memory: auto
  merge_shard_size: auto

  adapter_materialization_device: auto

  cpu_threads: auto

  moe_optimization: auto
```

Do not expose every option in the default UI.

---

# 22. Phase 19 — UI

## Performance section

Recommended design:

```text
Performance

Mode
● Auto — Recommended
○ Safe
○ Fast
○ Custom

Hardware
RTX 3060 12 GB
16 GB RAM
NVMe SSD

Resolved settings
✓ CUDA acceleration
✓ Sequence packing
✓ Unsloth checkpointing
✓ Hardware-aware DataLoader
✓ GPU merge
```

## Before training

Show estimates:

```text
Estimated VRAM
Estimated RAM
Effective batch size
Sequence utilization
```

## During training

Show:

```text
tokens/sec
samples/sec
VRAM
step time
loss
```

## During merge

Show:

```text
download
load
merge tensors
write shards
```

plus:

```text
GPU / CPU execution
disk throughput where available
```

---

# 23. Phase 20 — Benchmark Suite

Create a reproducible benchmark system.

## Suggested directory

```text
benchmarks/
├── training/
├── merge/
├── moe/
└── reports/
```

## Fine-tuning benchmark models

Use small public models in CI where practical.

Local/manual benchmark classes:

```text
1–3B dense
7–9B dense
12–14B dense
small MoE
large MoE where hardware permits
```

## Dataset shapes

Test:

```text
short examples
medium examples
long examples
mixed lengths
```

Packing gains are highly dataset-dependent.

## Merge benchmarks

Test:

```text
Linear
SLERP
TIES
DARE-TIES
Task Arithmetic
LoRA materialization + merge
```

## Hardware classes

At minimum:

```text
8 GB VRAM
12 GB VRAM
16 GB VRAM
24 GB VRAM
48+ GB VRAM
CPU-only merge
```

---

# 24. Benchmark Metrics

Fine-tuning:

```text
tokens/sec
samples/sec
step time
peak VRAM
peak RAM
GPU utilization
time-to-first-step
checkpoint duration
total runtime
final loss
```

Merge:

```text
total runtime
tensor merge time
model load time
write time
peak RAM
peak VRAM
CPU utilization
disk throughput
temporary disk usage
```

MoE:

```text
tokens/sec
peak VRAM
expert cache hit rate
expert transfer volume
router load balance
```

---

# 25. Quality Validation

Every optimization must be checked against a baseline.

## Fine-tuning

Use identical:

```text
model
dataset
seed
optimizer
LR
steps
batch semantics
LoRA configuration
```

Compare:

```text
loss curve
final loss
evaluation loss
task-specific eval
weight hashes where deterministic behavior allows
```

Small nondeterministic GPU differences are acceptable.

Systematic quality degradation is not.

---

## Merge

Validate tensor output numerically.

For deterministic merge methods:

```text
max absolute difference
mean absolute difference
relative difference
```

Optimized execution should match baseline within expected floating-point tolerances.

---

# 26. Regression Tests

Add tests for:

```text
Auto profile resolution
Safe profile
Fast profile
no CUDA
low VRAM
low RAM
high VRAM
packing auto
packing override
DataLoader override
MergeKit CUDA flags
low-cpu-memory decision
shard-size resolution
LoRA materialization device
MoE detection
runtime provenance
```

No performance optimization should remove existing safety checks such as task-vector lineage validation.

---

# 27. Recommended Implementation Order

## P0 — Immediate

### Merge

- add hardware-aware MergeKit `--cuda`;
- stop universally forcing `--low-cpu-memory`;
- make LoRA materialization GPU-aware;
- move CPU-thread decisions into a performance plan.

### Measurement

- implement accurate real tokens/sec telemetry.

These are the highest-value changes.

---

## P1 — Core acceleration

- automatic sequence packing;
- hardware-aware DataLoader;
- adaptive shard sizes;
- current tested Unsloth runtime;
- hardware profile;
- `PerformancePlanner`;
- Auto / Safe / Fast modes.

---

## P2 — Automatic optimization

- AutoTune benchmark;
- adaptive checkpointing;
- performance result caching;
- disk-aware merge strategy.

---

## P3 — Advanced architecture

- streaming LoRA materialization;
- MergeKit tensor-loader integration;
- asynchronous checkpoint/write paths;
- expert-aware MoE paging;
- expert prefetch/cache.

---

# 28. Suggested File Changes

## Existing

```text
runner/sytra_runner/backends/unsloth_sft.py
runner/sytra_runner/merge.py
runner/sytra_runner/config.py
runner/sytra_runner/model_planner.py
runner/sytra_runner/memory_hierarchy.py
runner/sytra_runner/backends/expert_pager.py
runner/sytra_runner/backends/moe_inference.py
```

## New

```text
runner/sytra_runner/performance/__init__.py
runner/sytra_runner/performance/hardware.py
runner/sytra_runner/performance/planner.py
runner/sytra_runner/performance/training_plan.py
runner/sytra_runner/performance/merge_plan.py
runner/sytra_runner/performance/benchmark.py
runner/sytra_runner/performance/disk.py
runner/sytra_runner/performance/moe.py
```

Potential UI changes should follow the existing Sytra frontend/application structure rather than introducing a separate performance UI subsystem.

---

# 29. Example TrainingPlan

```python
@dataclass
class TrainingPlan:
    mode: str

    packing: bool

    micro_batch_size: int
    gradient_accumulation_steps: int

    gradient_checkpointing: str

    dataloader_workers: int
    pin_memory: bool
    prefetch_factor: int | None
    persistent_workers: bool

    fp16: bool
    bf16: bool
    load_in_4bit: bool

    expected_vram_gb: float | None
```

---

# 30. Example MergePlan

```python
@dataclass
class MergePlan:
    mode: str

    cuda: bool
    low_cpu_memory: bool

    cpu_threads: int

    out_shard_size: str

    adapter_materialization_device: str

    storage_kind: str

    expected_ram_gb: float | None
    expected_vram_gb: float | None
```

---

# 31. Example Planner Flow

```text
Read config
   ↓
Detect hardware
   ↓
Inspect model
   ↓
Inspect dataset statistics
   ↓
Detect dense / MoE
   ↓
Resolve performance mode
   ↓
Build TrainingPlan or MergePlan
   ↓
Optional AutoTune
   ↓
Execute
   ↓
Collect real metrics
   ↓
Store provenance + benchmark result
```

---

# 32. Success Criteria

The performance project is considered successful when:

- Sytra automatically uses CUDA for compatible merge operations;
- Safe mode preserves low-memory behavior;
- Auto mode no longer unnecessarily forces CPU merge;
- LoRA merges can use GPU when memory allows;
- sequence packing is automatically enabled when useful;
- real tokens/sec metrics are reported;
- DataLoader settings are hardware-aware;
- performance plans are visible in telemetry;
- MoE models are detected explicitly;
- newer supported Unsloth MoE optimizations are preserved rather than bypassed;
- quality comparison benchmarks show no material degradation;
- large merges create less unnecessary temporary I/O;
- users can obtain better throughput without manually understanding low-level ML runtime flags.

---

# 33. Expected Outcome

Sytra should evolve from:

```text
GUI/MCP wrapper around training and merge engines
```

into:

```text
hardware-aware optimization layer
        +
Unsloth training engine
        +
MergeKit merge engine
        +
Sytra planning, telemetry, safety and UX
```

The differentiator should not be reimplementing Unsloth or MergeKit.

Sytra should intelligently determine how those engines should execute on the user's machine.

The final experience should remain:

```text
Choose model
Choose dataset
Choose training / merge strategy
Press Run
```

while Sytra internally handles:

```text
packing
batch planning
VRAM planning
DataLoader tuning
checkpoint strategy
CUDA merge
CPU thread tuning
disk strategy
MoE routing compatibility
expert memory strategy
runtime provenance
throughput measurement
```

This provides meaningful performance improvements while preserving the project's accessibility and local-first philosophy.
