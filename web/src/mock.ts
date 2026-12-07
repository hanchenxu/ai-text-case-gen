/** 13.1 页面骨架用的静态 mock 数据，结构严格对齐后端 TestSuite。 */
import type { ChangeEvent, Draft, GenerateResponse, TestSuite } from './types/api';

export const mockSuite: TestSuite = {
  requirement: '智能门锁远程开锁功能：覆盖成功开锁、指纹失败降级、越权拒绝。',
  cases: [
    {
      case_id: 'TC-001',
      title: '远程开锁成功',
      preconditions: ['用户已登录且为设备 owners', '门锁在线'],
      steps: ['打开 App 门锁页', '点击远程开锁', '输入正确密码'],
      expected_results: ['门锁解锁', 'App 显示开锁成功'],
      priority: 'P0',
      requirement_ref: 'R-远程开锁-01',
    },
    {
      case_id: 'TC-002',
      title: '指纹识别失败降级',
      preconditions: ['用户已登记指纹'],
      steps: ['连续 3 次录入错误指纹'],
      expected_results: ['提示指纹识别失败', '引导使用密码开锁'],
      priority: 'P1',
      requirement_ref: 'R-指纹-02',
    },
    {
      case_id: 'TC-003',
      title: '越权开锁他人设备',
      preconditions: ['用户非设备 owners'],
      steps: ['尝试远程开锁他人门锁'],
      expected_results: ['明确拒绝', '提示无权限'],
      priority: 'P0',
      requirement_ref: 'R-权限-03',
    },
  ],
};

export const mockGenerateResponse: GenerateResponse = {
  suite: mockSuite,
  session_id: 'mock-session-001',
  degraded: false,
  kind: 'normal',
  reason: '',
  score: 0.88,
  quality_attempts: 1,
  needs_confirmation: false,
  draft_id: null,
  high_risk_ids: [],
  restored_case_ids: [],
  restore_miss: false,
};

export const mockDraft: Draft = {
  draft_id: 'mockdraft01',
  session_id: 'mock-session-001',
  status: 'pending',
  suite: mockSuite,
  high_risk_ids: ['TC-001', 'TC-003'],
  created_at: '2026-12-04T15:00:00',
};

export const mockHistory: ChangeEvent[] = [
  {
    seq: 1, action: 'add', case_id: 'TC-001', ts: '2026-12-04T15:00:01',
    requirement: '智能门锁远程开锁', after: mockSuite.cases[0],
  },
  {
    seq: 2, action: 'add', case_id: 'TC-002', ts: '2026-12-04T15:00:01',
    requirement: '智能门锁远程开锁', after: mockSuite.cases[1],
  },
  {
    seq: 3, action: 'add', case_id: 'TC-003', ts: '2026-12-04T15:00:01',
    requirement: '智能门锁远程开锁', after: mockSuite.cases[2],
  },
  {
    seq: 4, action: 'update', case_id: 'TC-002', ts: '2026-12-04T15:05:00',
    requirement: '修正预期结果文案', before: mockSuite.cases[1], after: mockSuite.cases[1],
  },
];
