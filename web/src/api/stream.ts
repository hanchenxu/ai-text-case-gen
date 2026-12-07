/**
 * SSE 流式客户端（13.2）。
 *
 * 为什么不用 EventSource：后端 /generate/stream 是 POST + JSON body，
 * 而浏览器原生 EventSource 只支持 GET 且不能带 body。所以用 fetch + ReadableStream
 * 手动解析 SSE 帧（按 \n\n 分包，逐行解析 event:/data:）。
 *
 * 事件语义对齐后端 API 契约：
 * - start：带 rid，用于取消
 * - step：进度（title/n/out）
 * - ping：心跳，忽略
 * - result：out 是完整 GenerateResponse，才渲染用例
 * - error：out 是结构化错误（code/message/retryable）
 * - cancelled：用户取消，独立终态
 */

import type {
  GenerateRequest, GenerateResponse, StreamCancelled, StreamError, StreamEvent,
} from '../types/api';

export interface StreamHandlers {
  onStart?: (rid: string) => void;
  onStep?: (ev: StreamEvent) => void;
  onResult?: (resp: GenerateResponse) => void;
  onError?: (err: StreamError) => void;
  onCancelled?: (info: StreamCancelled) => void;
  onDone?: () => void;
}

/** 解析一段 SSE 文本为 (event, data) 列表；data 是 JSON 解析后的对象 */
function parseFrame(frame: string): StreamEvent | null {
  let eventName = '';
  const dataLines: string[] = [];
  for (const line of frame.split('\n')) {
    if (line.startsWith('event:')) eventName = line.slice(6).trim();
    else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim());
  }
  if (!eventName || dataLines.length === 0) return null;
  try {
    return { phase: eventName as StreamEvent['phase'], ...JSON.parse(dataLines.join('\n')) };
  } catch {
    return null;
  }
}

/**
 * 发起流式生成。返回 abort 函数（立即中断 fetch；服务端靠 GeneratorExit 自动取消）。
 * 更推荐用后端 /cancel：拿到 rid 后调 api.cancel()，SSE 会收到 cancelled 事件收尾。
 */
export function streamGenerate(req: GenerateRequest, handlers: StreamHandlers): () => void {
  const controller = new AbortController();

  (async () => {
    try {
      const res = await fetch('/api/generate/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(req),
        signal: controller.signal,
      });
      if (!res.ok || !res.body) {
        handlers.onError?.({
          code: 'network', message: `流式请求失败（${res.status}）`,
          retryable: true, http_status: res.status,
        });
        handlers.onDone?.();
        return;
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        // SSE 帧以空行分隔；一次 read 可能含多帧，也可能半帧，用 buffer 累积。
        let sep: number;
        while ((sep = buffer.indexOf('\n\n')) !== -1) {
          const frame = buffer.slice(0, sep);
          buffer = buffer.slice(sep + 2);
          const ev = parseFrame(frame);
          if (!ev) continue;

          switch (ev.phase) {
            case 'start':
              handlers.onStart?.(ev.rid ?? '');
              break;
            case 'step':
              handlers.onStep?.(ev);
              break;
            case 'ping':
              break; // 心跳，UI 可忽略
            case 'result':
              handlers.onResult?.(ev.out as GenerateResponse);
              break;
            case 'error':
              handlers.onError?.(ev.out as StreamError);
              break;
            case 'cancelled':
              handlers.onCancelled?.(ev.out as StreamCancelled);
              break;
          }
        }
      }
    } catch (e) {
      if ((e as Error).name !== 'AbortError') {
        handlers.onError?.({
          code: 'network', message: '连接中断，请检查后端服务', retryable: true, http_status: 0,
        });
      }
    } finally {
      handlers.onDone?.();
    }
  })();

  return () => controller.abort();
}
