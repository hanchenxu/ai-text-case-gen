/**
 * 用例表格：13.1 只展示，13.2 打开 editable 后支持行内编辑 + 勾选确认。
 * 用 antd Table 的 editable 行模式：点「编辑」把该行切成 Input/Select，保存时回写父状态。
 */
import { useState } from 'react';
import { Button, Input, Select, Space, Table, Tag } from 'antd';
import type { ColumnsType } from 'antd/es/table';
import type { Priority, TestCase } from '../types/api';

const PRIORITIES: Priority[] = ['P0', 'P1', 'P2', 'P3'];
const priorityColor: Record<Priority, string> = {
  P0: 'red', P1: 'orange', P2: 'blue', P3: 'default',
};

interface Props {
  cases: TestCase[];
  highRiskIds?: string[];
  editable?: boolean;
  selectedIds?: string[];
  onSelectionChange?: (ids: string[]) => void;
  onCaseChange?: (index: number, patch: Partial<TestCase>) => void;
}

export default function CaseTable({
  cases, highRiskIds = [], editable = false,
  selectedIds = [], onSelectionChange, onCaseChange,
}: Props) {
  const [editingKey, setEditingKey] = useState<string | null>(null);

  const editCell = (value: string, field: keyof TestCase, index: number) => (
    <Input
      size="small"
      value={value}
      onChange={(e) => onCaseChange?.(index, { [field]: e.target.value } as Partial<TestCase>)}
    />
  );

  const columns: ColumnsType<TestCase> = [
    {
      title: 'ID', dataIndex: 'case_id', width: 100,
      render: (v: string) => <code>{v}</code>,
    },
    {
      title: '标题', dataIndex: 'title', width: 220,
      render: (v: string, r, i) =>
        editingKey === r.case_id ? editCell(v, 'title', i) : (
          <Space size={4}>
            <span>{v}</span>
            {highRiskIds.includes(r.case_id) && <Tag color="red">高风险</Tag>}
          </Space>
        ),
    },
    {
      title: '优先级', dataIndex: 'priority', width: 100,
      render: (v: Priority, r, i) => editingKey === r.case_id ? (
        <Select
          size="small" value={v} options={PRIORITIES.map((p) => ({ value: p, label: p }))}
          onChange={(p) => onCaseChange?.(i, { priority: p })}
          style={{ width: 80 }}
        />
      ) : <Tag color={priorityColor[v]}>{v}</Tag>,
    },
    {
      title: '前置条件', dataIndex: 'preconditions',
      render: (v: string[]) => v.length ? <ul style={{ margin: 0, paddingLeft: 16 }}>{v.map((x, i) => <li key={i}>{x}</li>)}</ul> : '—',
    },
    {
      title: '步骤', dataIndex: 'steps',
      render: (v: string[]) => <ol style={{ margin: 0, paddingLeft: 16 }}>{v.map((x, i) => <li key={i}>{x}</li>)}</ol>,
    },
    {
      title: '预期结果', dataIndex: 'expected_results',
      render: (v: string[]) => <ul style={{ margin: 0, paddingLeft: 16 }}>{v.map((x, i) => <li key={i}>{x}</li>)}</ul>,
    },
    {
      title: '需求引用', dataIndex: 'requirement_ref', width: 140,
      render: (v: string, r, i) => editingKey === r.case_id ? editCell(v, 'requirement_ref', i) : v,
    },
  ];

  if (editable) {
    columns.push({
      title: '操作', key: 'op', width: 80, fixed: 'right',
      render: (_, r) => editingKey === r.case_id ? (
        <Button type="link" size="small" onClick={() => setEditingKey(null)}>完成</Button>
      ) : (
        <Button type="link" size="small" onClick={() => setEditingKey(r.case_id)}>编辑</Button>
      ),
    });
  }

  const rowSelection = editable ? {
    selectedRowKeys: selectedIds,
    onChange: (keys: React.Key[]) => onSelectionChange?.(keys.map(String)),
  } : undefined;

  return (
    <Table<TestCase>
      rowKey="case_id"
      columns={columns}
      dataSource={cases}
      rowSelection={rowSelection}
      pagination={false}
      size="small"
      scroll={{ x: 1100 }}
      locale={{ emptyText: '暂无用例，输入需求后点击生成' }}
    />
  );
}
