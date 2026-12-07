/**
 * 会话历史侧栏：展示 9.3/9.4 的确定性变更事件。
 *
 * 预期语义（用户反馈「不知道该显示什么」后补强）：
 * - 只显示**已定稿**的 add/delete/update/restore，不是「刚生成的用例」；
 * - P0 草稿停在待确认时，历史为空是正确行为，页面要明确说明；
 * - 每条事件给出：动作 + 用例 ID + 用例标题（更新显示前后）+ 触发需求 + 时间。
 */
import { Empty, List, Space, Tag, Typography } from 'antd';
import type { ChangeEvent } from '../types/api';

const { Paragraph, Text } = Typography;

const actionColor: Record<ChangeEvent['action'], string> = {
  add: 'green', delete: 'red', update: 'blue', restore: 'gold',
};
const actionLabel: Record<ChangeEvent['action'], string> = {
  add: '新增', delete: '删除', update: '更新', restore: '恢复',
};

function formatTs(ts: string): string {
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return ts;
  return d.toLocaleString('zh-CN', { hour12: false });
}

function short(text: string | undefined, max = 60): string {
  if (!text) return '';
  return text.length > max ? `${text.slice(0, max)}…` : text;
}

function titleLine(e: ChangeEvent): string {
  const before = e.before?.title;
  const after = e.after?.title;
  if (e.action === 'delete') return before ?? e.case_id;
  if (e.action === 'update' && before && after && before !== after) {
    return `${before} → ${after}`;
  }
  return after ?? before ?? e.case_id;
}

interface Props {
  events: ChangeEvent[];
  sessionId: string | null;
}

export default function HistorySidebar({ events, sessionId }: Props) {
  return (
    <div style={{ height: '100%', overflow: 'auto' }}>
      <Text strong>会话历史</Text>
      <Paragraph type="secondary" style={{ fontSize: 12, marginTop: 4, marginBottom: 8 }}>
        这里显示已定稿的变更（新增 / 删除 / 更新 / 恢复）。
        生成后若停在「待确认草稿」，历史为空是正常的；定稿后才会写入。
      </Paragraph>
      <Text type="secondary" style={{ fontSize: 12 }}>
        会话：{sessionId ?? '—'} · 共 {events.length} 条变更
      </Text>
      <div style={{ marginTop: 12 }}>
        {events.length === 0 ? (
          <Empty
            description="暂无已定稿变更（草稿未确认时为空）"
            image={Empty.PRESENTED_IMAGE_SIMPLE}
          />
        ) : (
          <List
            size="small"
            dataSource={events}
            renderItem={(e) => (
              <List.Item key={e.seq}>
                <List.Item.Meta
                  title={
                    <Space size={4} wrap>
                      <Tag color={actionColor[e.action]}>{actionLabel[e.action]}</Tag>
                      <code>{e.case_id}</code>
                      <Text type="secondary" style={{ fontSize: 11 }}>#{e.seq}</Text>
                    </Space>
                  }
                  description={
                    <div style={{ fontSize: 12, lineHeight: 1.5 }}>
                      <div>{titleLine(e)}</div>
                      {e.requirement && (
                        <div style={{ fontSize: 11, color: '#888' }}>
                          触发：{short(e.requirement)}
                        </div>
                      )}
                      <div style={{ fontSize: 11, color: '#999' }}>{formatTs(e.ts)}</div>
                    </div>
                  }
                />
              </List.Item>
            )}
          />
        )}
      </div>
    </div>
  );
}
