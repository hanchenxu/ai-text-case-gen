import { defineConfig, loadEnv } from 'vite';
import react from '@vitejs/plugin-react';

// 13.x 前端开发配置：
// - 后端 API 通过 /api 代理，前端代码只写相对路径，避免把后端地址写死。
// - 代理目标默认 8000，可用 VITE_API_TARGET 覆盖（如端口被占用时）。
// - SSE 需要关闭代理缓冲，否则事件会被攒到最后一次性吐出（与后端 X-Accel-Buffering 同理）。
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '');
  const target = env.VITE_API_TARGET || 'http://127.0.0.1:8000';
  return {
    plugins: [react()],
    server: {
      port: 5173,
      proxy: {
        '/api': {
          target,
          changeOrigin: true,
          rewrite: (path) => path.replace(/^\/api/, ''),
          configure: (proxy) => {
            proxy.on('proxyRes', (proxyRes) => {
              if (proxyRes.headers['content-type']?.includes('text/event-stream')) {
                proxyRes.headers['cache-control'] = 'no-cache, no-transform';
              }
            });
          },
        },
      },
    },
  };
});
