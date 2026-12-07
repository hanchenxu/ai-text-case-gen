/** 流式进度面板：实时展示 SSE step 事件，让前端能"看到生成过程"。 */
import { Empty, List, Spin, Tag, Typography } from 'antd';
import type { StreamEvent } from '../types/api';

interface Props {
  steps: StreamEvent[];
  running: boolean;
  rid: string | null;
}

function brief(v: unknown): string {
  if (v === null || v === undefined) return '';
  if (typeof v === 'string') return v;
  try {
    const s = JSON.stringify(v);
    return s.length > 120 ? s.slice(0, 120) + '…' : s;
  } catch {
    return String(v);
  }
}

export default function StreamProgress({ steps, running, rid }: Props) {
  return (
    <div>
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8 }}>
        <Typography.Text strong>生成过程</Typography.Text>
        {running && <Spin size="small" />}
        {rid && <Tag color="blue" style={{ fontSize: 11 }}>rid: {rid}</Tag>}
        <Typography.Text type="secondary" style={{ fontSize: 11 }}>
          {steps.length} 步
        </Typography.Text>
      </div>
      {steps.length === 0 ? (
        <Empty description="等待生成…" image={Empty.PRESENTED_IMAGE_SIMPLE} />
      ) : (
        <List
          size="small"
          dataSource={steps}
          renderItem={(ev) => (
            <List.Item key={`${ev.n}-${ev.title}`}>
              <List.Item.Meta
                title={<span><Tag>{ev.n || '·'}</Tag>{ev.title}</span>}
                description={brief(ev.out) && (
                  <span style={{ fontSize: 11, color: '#888' }}>{brief(ev.out)}</span>
                )}
              />
            </List.Item>
          )}
        />
      )}
    </div>
  );
}
