/** 与后端 schemas 对齐的接口类型定义。 */

export interface ApiResponse<T> {
  code: number;
  message: string;
  data: T;
}

export interface ParamOption {
  label: string;
  value: string | number | boolean;
}

export interface ParamSpec {
  name: string;
  label: string;
  type: "number" | "slider" | "select" | "switch";
  default: unknown;
  minimum?: number | null;
  maximum?: number | null;
  step?: number | null;
  options: ParamOption[];
  description?: string | null;
}

export interface DatasetMeta {
  id: string;
  name: string;
  chapter: string;
  task: string;
  modality: string;
  description: string;
  class_names: string[];
  sample_count: number;
  example_image?: string | null;
  source: string;
}

export interface DatasetDetail extends DatasetMeta {
  splits: Record<string, number>;
  notes: string[];
}

export interface SampleRef {
  index: number;
  split: string;
  label?: number | null;
  label_name?: string | null;
  path?: string | null;
  url?: string | null;
}

export interface SampleList {
  dataset_id: string;
  split: string;
  total: number;
  items: SampleRef[];
}

export type ModelLevel = "trainable" | "pretrained" | "structure";

export interface ModelPreprocess {
  input_size: number[];
  channel_order: "RGB" | "BGR";
  mean: number[];
  std: number[];
  resize: "letterbox" | "stretch" | "center_crop";
}

export interface ModelMetric {
  name: string;
  value: number;
  note: string;
}

export interface ModelMeta {
  id: string;
  name: string;
  alias?: string | null;
  chapter: string;
  task: string;
  level: ModelLevel;
  year?: number | null;
  venue?: string | null;
  paper_url?: string | null;
  code_url?: string | null;
  innovation: string;
  params: string;
  structure_note: string;
  pros: string[];
  cons: string[];
  datasets: string[];
  hyperparams: ParamSpec[];
  weight_path?: string | null;
  preprocess?: ModelPreprocess | null;
  labels?: string[];
  metrics?: ModelMetric[];
  implemented: boolean;
}

export type CaseInputName = "left" | "right" | "mask";

export interface CaseInputs {
  left?: string | null;
  right?: string | null;
  mask?: string | null;
}

export interface CaseMeta {
  id: string;
  name: string;
  chapter: string;
  description: string;
  implementation: "backend" | "frontend" | "hybrid";
  params: ParamSpec[];
  implemented: boolean;
  supported_inputs: CaseInputName[];
}

export interface CaseRequest {
  params: Record<string, unknown>;
  image?: string | null;
  inputs?: CaseInputs | null;
  dataset_id?: string | null;
  sample_index?: number | null;
}

export interface CaseOutput {
  images: Record<string, unknown>[];
  overlay?: Record<string, unknown> | null;
  charts: Record<string, unknown>[];
  steps: Record<string, unknown>[];
  metrics: Record<string, unknown>;
  message: string;
}

export type TaskState =
  | "created"
  | "queued"
  | "running"
  | "succeeded"
  | "failed"
  | "cancelled";

export interface TrainRequest {
  model_id: string;
  dataset_id: string;
  hyperparams: Record<string, unknown>;
}

export interface TrainTaskInfo {
  id: string;
  model_id: string;
  dataset_id: string;
  hyperparams: Record<string, unknown>;
  state: TaskState;
  progress: number;
  current_epoch: number;
  total_epochs: number;
  created_at: string;
  started_at?: string | null;
  finished_at?: string | null;
  error?: string | null;
  result_url?: string | null;
}

export interface MetricPoint {
  epoch: number;
  loss?: number | null;
  accuracy?: number | null;
  val_loss?: number | null;
  val_accuracy?: number | null;
  miou?: number | null;
  loss_box?: number | null;
  loss_cls?: number | null;
  precision?: number | null;
  recall?: number | null;
  map50?: number | null;
  loss_g?: number | null;
  loss_d?: number | null;
  d_real?: number | null;
  d_fake?: number | null;
  pck?: number | null;
  visuals?: Record<string, unknown>;
}

export interface ErrorSample {
  dataset_id: string;
  index: number;
  true_label: string;
  predicted_label: string;
  url?: string | null;
}

export interface EvaluationResult {
  task_id: string;
  accuracy?: number | null;
  top5_accuracy?: number | null;
  map50?: number | null;
  pck?: number | null;
  precision?: number | null;
  recall?: number | null;
  confusion_matrix: number[][];
  class_names: string[];
  error_samples: ErrorSample[];
  embedding: Record<string, unknown>[];
}

export interface ComparisonItem {
  task_id: string;
  model_id: string;
  model_name: string;
  params: string;
  accuracy?: number | null;
  top5_accuracy?: number | null;
  confusion_matrix: number[][];
  class_names: string[];
  finished_at?: string | null;
}

export interface AssistantStepPayload {
  title?: string;
  description?: string;
  formula?: string;
}

export interface ScriptRequest {
  chapter_title: string;
  case_id: string;
  case_name: string;
  params: Record<string, unknown>;
  metrics: Record<string, unknown>;
  steps: AssistantStepPayload[];
  offline_draft: string;
}

export interface ScriptResult {
  script: string;
  source: "llm" | "offline";
  model: string;
  message: string;
}

export interface AssistantStatus {
  configured: boolean;
  model: string;
  vision: {
    configured: boolean;
    model: string;
  };
}

export interface AssistantControlPayload {
  handle: string;
  type: string;
  value: unknown;
  label: string;
  minimum?: number | null;
  maximum?: number | null;
  step?: number | null;
  options?: { label: string; value: string }[];
}

export interface AssistantUiActionPayload {
  handle: string;
  label: string;
  kind: string;
}

export interface AssistantChatContext {
  chapter_id: string;
  chapter_title: string;
  case_id: string;
  case_name: string;
  page_title: string;
  params: Record<string, unknown>;
  metrics: Record<string, unknown>;
  steps: { title?: string; description?: string; formula?: string }[];
  controls: Record<string, AssistantControlPayload>;
  nav_candidates: { path: string; label: string }[];
  images: number;
  charts: number;
  /** 当前页面可见内容摘要（标题/按钮/图像说明/表格），用于页面答疑。 */
  page_content: string;
  /** 页面注册的可代执行动作（导出、运行、打开报告等），CLICK 只能使用其中句柄。 */
  ui_actions: AssistantUiActionPayload[];
  /** 图表数据表、指标与统计摘要，用于数据分析。 */
  data_digest: Record<string, unknown>;
}

export interface AssistantChatRequest {
  question: string;
  action: string;
  context: AssistantChatContext;
  history: { role: "user" | "assistant"; content: string }[];
  image?: string;
  offline_answer: string;
}
