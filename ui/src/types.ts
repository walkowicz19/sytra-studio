/**
 * Sytra Studio – shared TypeScript types mirroring Rust contracts
 */

export type BackendKind = 'cuda' | 'mps' | 'cpu' | 'auto'
export type TrainMode   = 'sft' | 'dpo' | 'orpo' | 'cpo'
export type AdapterType = 'lora' | 'qlora' | 'dora'
export type Schedule    = 'cosine' | 'linear' | 'constant'
export type MergeMethod = 'slerp' | 'multi_slerp' | 'nuslerp' | 'ties' | 'dare_ties' | 'dare_linear' | 'task_arithmetic' | 'linear' | 'passthrough' | 'moe'
export type OpStatus    = 'running' | 'done' | 'error' | 'stopped'
export type Verdict     = 'green' | 'amber' | 'red'

export interface HfParams {
  repo_id:  string
  split:    string
  revision?: string
  jsonl_path?: string
}

export interface ModelDownloadStatus {
  repo_id: string
  status: string
  downloaded_gb: number
  total_gb: number
  pct: number
  speed_mbps: number
  eta_seconds: number
  eta_formatted: string
  current_file: string
  shard_index: number
  total_shards: number
  timestamp: number
  error?: string | null
}

export interface LocalModelItem {
  id: string
  name: string
  category: 'downloaded' | 'hf-cache' | 'lm-studio' | 'finetuned' | 'merged' | 'custom'
  path: string
  size_gb: number
  format: string
}

export interface MoeIndexResult {
  runtime_manifest: string
  experts_indexed: number
  dense_bytes: number
  forward_verified: boolean
}

export interface AdapterConfig {
  kind:           AdapterType
  rank:           number
  alpha:          number
  dropout:        number
  target_modules: string[]
  quant_bits?:    4 | 8 | null
  use_rslora?:    boolean
  moe_topology?:  'attention' | 'moe_hybrid' | 'moe_full'
}

export interface OptimConfig {
  learning_rate:         number
  schedule:              Schedule
  warmup_steps:          number
  weight_decay:          number
  grad_accumulation_steps: number
  router_lr_ratio?: number | null
  router_aux_coef?: number | null
}

export interface TrainParams {
  max_steps?:  number
  epochs?:     number
  batch_size:  number
  max_seq_len: number
  save_every:  number
  packing:     boolean | 'auto'
  neftune_noise_alpha?: number | null
}

export interface RunConfig {
  version:   number
  run_id?:   string
  train_mode: TrainMode
  model:     string
  backend:   { kind: BackendKind; judge_model?: string }
  data:      HfParams
  train_dataset?: string
  val_dataset?: string
  adapter:   AdapterConfig
  optim:     OptimConfig
  train:     TrainParams
  algo?:     { completion_only_loss?: boolean }
  init_adapter?: string
  performance?: { mode: 'auto' | 'safe' | 'fast' | 'custom'; training_engine?: 'auto' | 'helix'; activation_memory_mb?: number; helix_prefetch?: boolean; prefetch_pinned_memory_mb?: number }
  output:    { adapter_path: string; resume_from_checkpoint?: string; resume_from?: string }
}

export interface ModelEntry {
  name:       string
  family:     string
  param_count: number
  arch:       string
  dtype:      string
  vram_fp16_mb: number
  license:    string
  hf_id:      string
}

export interface MergeModel {
  model:  string
  weight: number
}

export interface MergeConfig {
  merge_method: MergeMethod
  models:       MergeModel[]
  base_model?:  string
  output:       { model_path: string }
}

export interface TelemetryLine {
  type:    'metric' | 'event' | 'log'
  epoch?:  number
  step?:   number
  loss?:   number
  lr?:     number
  grad_norm?: number
  progress?: number
  stage?:  string
  heartbeat?: boolean
  event?:  string
  payload?: Record<string, unknown>
  message?: string
  level?:  string
  line?:   string
  stream?: string
  ts?:     string | number
}

export interface OpRecord {
  op_id:        string
  kind:         'train' | 'merge'
  status:       OpStatus
  artifact_path: string
  config:       unknown
  provenance?:  string
}

export interface GuiderRecipe {
  model:      ModelEntry
  adapter:    AdapterConfig
  reason:     string
  fits_vram:  boolean
}

export interface CompatResult {
  verdict: Verdict
  reason:  string
  fingerprint?: string | null
}

/** Live telemetry chart data point */
export interface DataPoint { step: number; value: number }

/** Model catalog entry for the Model Hub download page */
export interface ModelAlert {
  level: 'info' | 'warning' | 'danger' | string
  code: string
  message: string
  blocks_download: boolean
}

export interface CatalogEntry {
  id:          string   // HuggingFace repo ID
  name:        string   // Human-readable name
  size_gb:     number   // Approximate size in GB
  format:      string
  tags:        string[]
  recommended: boolean  // Recommended for this user's hardware
  architecture?: string
  license?: string
  downloadable?: boolean
  gated?: boolean
  alert_level?: string
  alerts?: ModelAlert[]
  param_count?: number
  moe_active_params?: number | null
}

export interface AppSettings {
  hf_cache_dir: string | null
  main_memory_limit_mb: number | null
  tokenless_download: boolean
  low_bit_mode: number | null
  vram_expert_cache_mb: number | null
  default_context_window: number
  default_temperature: number
  enable_flash_attention: boolean
  kv_cache_quant: string
  vram_limit_mb?: number | null
  cpu_kv_cache?: boolean
}


export interface OllamaModelInfo {
  name: string
  size_gb: number
  parameter_size: string
  quantization: string
  language_scope?: 'multilingual' | 'english' | 'unknown'
}

export interface LiveProvidersStatus {
  sytra_running: boolean
  sytra_models: string[]
  ollama_running: boolean
  ollama_installed: boolean
  ollama_models: OllamaModelInfo[]
  lmstudio_running: boolean
  lmstudio_models: string[]
}

export interface ChatTargetsReport {
  providers: LiveProvidersStatus
  local_models: LocalModelItem[]
}

export type AgentAvatarKind = 'pochi' | 'kitsune' | 'mochi' | 'owl' | 'custom'
export type AgentComputerMode = 'sandbox' | 'dedicated' | 'pc_ask' | 'pc_auto'

export interface AgentProfile {
  id: string
  name: string
  role: string
  system_prompt: string
  avatar_kind: AgentAvatarKind
  avatar_url?: string | null
  provider?: string | null
  model_id?: string | null
  endpoint_url?: string | null
  skill_ids: string[]
  computer_mode: AgentComputerMode
  routine_enabled: boolean
  routine_interval_mins: number
  routine_prompt: string
  last_routine_at?: number | null
}

export interface MemoryEntry {
  id: string
  agent_id: string
  session_id: string
  session_title: string
  kind: 'fact' | 'compaction' | 'routine'
  summary: string
  tags: string[]
  created_at: number
}

export interface VoiceRuntimeStatus {
  env_ready: boolean
  whisper_model_ready: boolean
  server_running: boolean
  installing: boolean
  stage: 'idle' | 'installing_env' | 'downloading_model' | 'starting' | 'installed' | 'ready' | 'error' | string
  message: string
  error?: string | null
  active_port?: number | null
  model_dir: string
  model: string
}

export interface AgentRunResult {
  run_id: string
  status: string
  started_at: number
  finished_at?: number
  summary?: string
  error?: string | null
}

export interface AgentRuntimeStatus {
  available: boolean
  enabled: boolean
  startup_supported?: boolean
  startup_enabled?: boolean
  jobs: Record<string, AgentRunResult & { history?: AgentRunResult[] }>
}

export interface VoiceTranscriptResponse {
  text: string
  language: string
  duration_sec: number
  language_probability?: number
}
