/**
 * 13.x 前端类型：与后端 OpenAPI 契约（docs/api.md）逐字段对齐。
 * 关键：SSE 的 payload 嵌在 out 里，不能按顶层取——这是 12.1/12.3 踩过的坑。
 */

export type Priority = 'P0' | 'P1' | 'P2' | 'P3';

export interface TestCase {
  case_id: string;
  title: string;
  preconditions: string[];
  steps: string[];
  expected_results: string[];
  priority: Priority;
  requirement_ref: string;
}

export interface TestSuite {
  requirement: string;
  cases: TestCase[];
}

/** POST /generate 响应（前端只用得到这些字段，其余可观测元数据略） */
export interface GenerateResponse {
  suite: TestSuite;
  session_id: string | null;
  degraded: boolean;
  kind: string;
  reason: string;
  score: number | null;
  quality_attempts: number;
  needs_confirmation: boolean;
  draft_id: string | null;
  high_risk_ids: string[];
  restored_case_ids: string[];
  restore_miss: boolean;
}

export interface GenerateRequest {
  requirement: string;
  session_id?: string | null;
  need_confirmation?: boolean;
}

/** SSE 事件：phase 决定 data.out 的结构 */
export type StreamPhase = 'start' | 'step' | 'ping' | 'result' | 'error' | 'cancelled';

export interface StreamEvent {
  phase: StreamPhase;
  n?: string;
  title?: string;
  inp?: unknown;
  out?: unknown;
  rid?: string;
}

export interface StreamError {
  code: string;
  message: string;
  retryable: boolean;
  http_status: number;
  detail?: string;
}

export interface StreamCancelled {
  rid: string;
  message: string;
}

export type DraftStatus = 'pending' | 'approved' | 'rejected';

export interface Draft {
  draft_id: string;
  session_id: string;
  status: DraftStatus;
  suite: TestSuite;
  high_risk_ids: string[];
  created_at: string;
}

export interface DraftListResponse {
  session_id: string;
  drafts: Draft[];
  total: number;
}

export type ConfirmAction = 'approve' | 'reject' | 'edit';

export interface ConfirmRequest {
  draft_id: string;
  action: ConfirmAction;
  note?: string;
  edited_suite?: TestSuite;
}

export interface ConfirmResponse {
  status: DraftStatus;
  suite: TestSuite | null;
  change_events: number;
}

/** 9.4 变更事件：历史反映「实际发生了什么」，不是生成中的用例。 */
export interface ChangeEvent {
  seq: number;
  /** 后端字段是 ts（ISO 8601）；旧前端写的 at 会显示 undefined。 */
  ts: string;
  action: 'add' | 'delete' | 'update' | 'restore';
  case_id: string;
  requirement?: string;
  before?: TestCase | null;
  after?: TestCase | null;
}

export interface HistoryResponse {
  session_id: string;
  events: ChangeEvent[];
  total: number;
}
