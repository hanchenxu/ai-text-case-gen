/**
 * REST 客户端：所有请求走 /api 前缀（Vite 代理到后端 8000）。
 * 错误统一抛 ApiError，携带后端分类码/retryable，供 UI 决定提示与重试。
 */
import type {
  ConfirmRequest,
  ConfirmResponse,
  DraftListResponse,
  GenerateRequest,
  GenerateResponse,
  HistoryResponse,
} from '../types/api';

export class ApiError extends Error {
  constructor(
    public code: string,
    message: string,
    public retryable: boolean,
    public httpStatus: number,
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`/api${path}`, {
      ...init,
      headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
    });
  } catch (e) {
    throw new ApiError('network', '无法连接服务，请检查后端是否已启动', true, 0);
  }

  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new ApiError(
      res.headers.get('X-Error-Code') ?? body.code ?? 'unknown',
      body.detail ?? `请求失败（${res.status}）`,
      res.headers.get('X-Retryable') === 'true',
      res.status,
    );
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<{ status: string }>('/health'),

  generate: (req: GenerateRequest) =>
    request<GenerateResponse>('/generate', { method: 'POST', body: JSON.stringify(req) }),

  confirm: (req: ConfirmRequest) =>
    request<ConfirmResponse>('/confirm', { method: 'POST', body: JSON.stringify(req) }),

  drafts: (sessionId: string) =>
    request<DraftListResponse>(`/drafts/${encodeURIComponent(sessionId)}`),

  history: (sessionId: string) =>
    request<HistoryResponse>(`/sessions/${encodeURIComponent(sessionId)}/history`),

  cancel: (rid: string) =>
    request<{ rid: string; cancelled: boolean; message: string }>('/cancel', {
      method: 'POST',
      body: JSON.stringify({ rid }),
    }),
};
