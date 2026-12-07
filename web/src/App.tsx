/**
 * 前端主界面（13.1 骨架 → 13.2 接真实 SSE → 13.3 导出）。
 * 生成走 /generate/stream（过程事件流），用例随 result 一次性渲染；
 * 含 P0 时进入草稿态，调 /confirm 定稿；支持中途取消与历史刷新。
 */
import { useEffect, useState } from 'react';
import {
  Alert, Button, Card, ConfigProvider, Descriptions, Input, Layout, Modal,
  Space, Statistic, Tag, Typography, message,
} from 'antd';
import zhCN from 'antd/locale/zh_CN';
import {
  CheckCircleOutlined, DownloadOutlined, PlayCircleOutlined, StopOutlined,
} from '@ant-design/icons';
import CaseTable from './components/CaseTable';
import HistorySidebar from './components/HistorySidebar';
import StreamProgress from './components/StreamProgress';
import { api, ApiError } from './api/client';
import { streamGenerate } from './api/stream';
import { exportCsv, exportJson } from './api/export';
import type {
  ChangeEvent, GenerateResponse, StreamError, StreamEvent, TestCase,
} from './types/api';

const { Header, Content, Sider } = Layout;
const { TextArea } = Input;
const { Title, Paragraph } = Typography;

const DEFAULT_REQUIREMENT =
  '为智能门锁远程开锁功能生成测试用例，覆盖成功开锁、指纹识别失败降级、越权拒绝他人设备。';

export default function App() {
  const [requirement, setRequirement] = useState(DEFAULT_REQUIREMENT);
  const [sessionId, setSessionId] = useState<string>('');
  const [needConfirmation, setNeedConfirmation] = useState(true);
  const [response, setResponse] = useState<GenerateResponse | null>(null);
  const [cases, setCases] = useState<TestCase[]>([]);
  const [history, setHistory] = useState<ChangeEvent[]>([]);
  const [steps, setSteps] = useState<StreamEvent[]>([]);
  const [running, setRunning] = useState(false);
  const [rid, setRid] = useState<string | null>(null);
  const [stalled, setStalled] = useState(false);
  const [editable, setEditable] = useState(false);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [draftModal, setDraftModal] = useState(false);
  // 16.2：跨刷新恢复的待确认草稿（后端 /drafts/{sid} 只给摘要，不含 suite）。
  const [pendingDraft, setPendingDraft] = useState<{
    draft_id: string; high_risk_ids: string[]; created_at: string;
  } | null>(null);

  // 13.2：生成完成后刷新会话历史（草稿态未写库，定为 0 条也符合预期）。
  const refreshHistory = async (sid: string) => {
    try {
      const data = await api.history(sid);
      setHistory(data.events);
    } catch {
      setHistory([]);
    }
  };

  // 16.2 FMEA「草稿 pending 跨刷新」：后端已有 /drafts/{sid}，
  // 但前端此前只在本次生成后持有草稿态，刷新页面就丢失确认入口。
  // 显式按钮拉取（而非自动猜 session_id）：用户填了 ID 才查，语义清晰。
  const restoreDraft = async () => {
    const sid = sessionId.trim();
    if (!sid) { message.warning('请先填写会话 ID'); return; }
    try {
      const data = await api.drafts(sid);
      const pending = data.drafts.find((d) => d.status === 'pending');
      if (!pending) {
        setPendingDraft(null);
        message.info('该会话没有待确认草稿');
        return;
      }
      setPendingDraft({
        draft_id: pending.draft_id,
        high_risk_ids: pending.high_risk_ids ?? [],
        created_at: pending.created_at,
      });
      setResponse(null);   // 没有 suite，表格不预填；确认由用户据需求判断
      setCases([]);
      message.success('已找到待确认草稿');
    } catch (e) {
      message.warning(e instanceof ApiError ? e.message : '查询草稿失败');
    }
  };

  // 16.2：恢复的草稿确认后清掉 pending 标记（approve/reject 都算处理完）。
  const clearPendingDraft = () => setPendingDraft(null);

  const handleGenerate = () => {
    if (!requirement.trim()) { message.warning('请输入需求描述'); return; }
    setRunning(true);
    setStalled(false);
    setSteps([]);
    setRid(null);
    setResponse(null);
    setCases([]);
    setSelectedIds([]);
    clearPendingDraft();

    const sid = sessionId.trim() || `web-${Date.now()}`;
    setSessionId(sid);

    streamGenerate(
      { requirement, session_id: sid, need_confirmation: needConfirmation },
      {
        onStart: (r) => setRid(r),
        onStep: (ev) => setSteps((prev) => [...prev, ev]),
        onResult: (resp) => {
          setResponse(resp);
          setCases(resp.suite.cases);
          setEditable(false);
          if (resp.needs_confirmation && resp.draft_id) {
            setDraftModal(true);
          } else {
            void refreshHistory(sid);
            message.success(`生成完成：${resp.suite.cases.length} 条用例`);
          }
        },
        onError: (err: StreamError) => {
          setStalled(err.retryable);
          message.error(`${err.message}${err.code ? `（${err.code}）` : ''}`);
        },
        onCancelled: () => {
          message.info('生成已按请求停止，未写入会话历史');
        },
        onDone: () => setRunning(false),
      },
    );
  };

  const handleCancel = async () => {
    if (!rid) { message.warning('尚未取得 rid，请稍候'); return; }
    try {
      await api.cancel(rid);
      message.info('已发送停止请求，将在下一个检查点生效');
    } catch (e) {
      message.warning(e instanceof ApiError ? e.message : '取消请求失败');
    }
  };

  const handleConfirm = async (action: 'approve' | 'reject') => {
    // 16.2：确认来源可以是本次生成的 response，也可以是跨刷新恢复的 pendingDraft。
    const draftId = response?.draft_id ?? pendingDraft?.draft_id;
    if (!draftId) return;
    try {
      if (action === 'reject') {
        await api.confirm({
          draft_id: draftId, action: 'reject', note: '前端驳回',
        });
        setDraftModal(false);
        clearPendingDraft();
        // 驳回=丢弃草稿：不能让被驳回的用例继续出现在表格里被导出。
        setResponse(null);
        setCases([]);
        setSelectedIds([]);
        await refreshHistory(sessionId);
        message.info('已驳回草稿，未写入会话历史');
        return;
      }

      // 关掉弹窗后用户仍可编辑表格；有改动就走 /confirm 的 edit 分支，
      // 否则 approve 只定稿草稿原文。不能在 UI 上改了却让后端存旧版。
      // 恢复的草稿（无 response）：后端 approve 会返回 suite，据此回填表格。
      const edited = Boolean(response) &&
        JSON.stringify(cases) !== JSON.stringify(response!.suite.cases);
      const res = await api.confirm({
        draft_id: draftId,
        action: edited ? 'edit' : 'approve',
        ...(edited ? { edited_suite: { ...response!.suite, cases } } : {}),
        note: edited ? '前端编辑后定稿' : '前端确认通过',
      });
      setDraftModal(false);
      clearPendingDraft();
      if (res.suite) {
        setCases(res.suite.cases);
        // 恢复草稿没有 response，定稿后回填一个最小响应以便导出/展示。
        if (!response) {
          setResponse({
            suite: res.suite, session_id: sessionId, degraded: false, kind: '',
            reason: '', score: null, quality_attempts: 1, needs_confirmation: false,
            draft_id: null, high_risk_ids: [], restored_case_ids: [], restore_miss: false,
          });
        }
      }
      // 确认后清除草稿态：否则「待人工确认」标签与导出禁用状态不会更新。
      setResponse((prev) => prev ? {
        ...prev,
        suite: res.suite ?? prev.suite,
        needs_confirmation: false,
        draft_id: null,
        high_risk_ids: [],
      } : prev);
      await refreshHistory(sessionId);
      message.success(edited ? '已保存修改并定稿，用例写入会话历史' : '已定稿，用例写入会话历史');
    } catch (e) {
      message.error(e instanceof ApiError ? e.message : '确认失败');
    }
  };

  const handleCaseChange = (index: number, patch: Partial<TestCase>) => {
    setCases((prev) => prev.map((c, i) => (i === index ? { ...c, ...patch } : c)));
  };

  // 草稿态：本次生成的 needs_confirmation 或跨刷新恢复的 pendingDraft。
  const activeDraft = Boolean(response?.needs_confirmation || pendingDraft);
  // 1早期版本：导出用定稿后的用例；草稿态（含跨刷新恢复的）要先确认。
  const canExport = response && !activeDraft;
  // 用户反馈「取消弹窗后无法二次编辑」：关窗后仍可改表格，定稿时按 edit 写回。
  const draftDirty = Boolean(
    response && JSON.stringify(cases) !== JSON.stringify(response.suite.cases),
  );
  const handleExport = (kind: 'csv' | 'json') => {
    if (!canExport) { message.warning('请先确认草稿再导出'); return; }
    const suite = { ...response!.suite, cases };
    (kind === 'csv' ? exportCsv : exportJson)(suite, sessionId || 'cases');
    message.success(`已导出 ${kind.toUpperCase()}`);
  };

  // 首次加载探活，后端没起时给明确提示（不白屏）。
  useEffect(() => {
    api.health().catch(() => message.warning('后端服务未启动，请先运行 uvicorn app.main:app'));
  }, []);

  return (
    <ConfigProvider locale={zhCN}>
      <Layout style={{ minHeight: '100vh' }}>
        <Header style={{ background: '#001529', display: 'flex', alignItems: 'center' }}>
          <Title level={4} style={{ color: '#fff', margin: 0 }}>
            测试用例生成 Agent
          </Title>
          <Tag color="blue" style={{ marginLeft: 16 }}>13.2 流式生成 + 人工确认</Tag>
        </Header>

        <Layout>
          <Content style={{ padding: 24 }}>
            <Card title="需求输入" size="small" style={{ marginBottom: 16 }}>
              <TextArea
                rows={3}
                value={requirement}
                onChange={(e) => setRequirement(e.target.value)}
                placeholder="输入 PRD 需求描述…"
                disabled={running}
              />
              <div style={{ marginTop: 12 }}>
                <Space wrap>
                  <Button
                    type="primary" icon={<PlayCircleOutlined />}
                    onClick={handleGenerate} loading={running}
                  >
                    {running ? '生成中…' : '生成测试用例'}
                  </Button>
                  <Button
                    danger icon={<StopOutlined />}
                    onClick={handleCancel} disabled={!running || !rid}
                  >
                    停止生成
                  </Button>
                  <Input
                    style={{ width: 180 }}
                    placeholder="会话 ID（留空自动生成）"
                    value={sessionId}
                    onChange={(e) => setSessionId(e.target.value)}
                    disabled={running}
                  />
                  <Button size="small" onClick={() => void restoreDraft()} disabled={running}>
                    恢复待确认草稿
                  </Button>
                  <label style={{ fontSize: 13 }}>
                    <input
                      type="checkbox" checked={needConfirmation}
                      onChange={(e) => setNeedConfirmation(e.target.checked)}
                      disabled={running}
                    /> P0 需人工确认
                  </label>
                </Space>
              </div>
            </Card>

            {stalled && (
              <Alert
                type="warning" showIcon closable
                message="服务暂时不可用"
                description="模型服务繁忙或超时，用例未生成。请稍后重试。"
                style={{ marginBottom: 16 }}
                onClose={() => setStalled(false)}
              />
            )}

            {pendingDraft && !response?.needs_confirmation && (
              <Alert
                type="warning" showIcon
                message="发现待确认草稿（跨刷新恢复）"
                description={
                  `草稿 ${pendingDraft.draft_id.slice(0, 8)} · 高风险用例 ${pendingDraft.high_risk_ids.join('、') || '—'} · 创建于 ${new Date(pendingDraft.created_at).toLocaleString()}。后端仅存摘要，确认后可回填用例并导出。`
                }
                action={
                  <Button size="small" onClick={() => setDraftModal(true)}>去确认</Button>
                }
                style={{ marginBottom: 16 }}
              />
            )}
            {response?.needs_confirmation && (
              <Alert
                type="warning" showIcon
                message="草稿待确认，尚未写入会话历史"
                description={
                  draftDirty
                    ? '你已修改用例；可继续编辑，点「继续确认」后会保存修改并定稿。'
                    : '若刚才关闭了确认窗口，可点「继续确认」重新打开；也可先「编辑用例」修改后再定稿。'
                }
                action={
                  <Button size="small" onClick={() => setDraftModal(true)}>
                    继续确认
                  </Button>
                }
                style={{ marginBottom: 16 }}
              />
            )}

            {(running || steps.length > 0) && (
              <Card size="small" style={{ marginBottom: 16 }}>
                <StreamProgress steps={steps} running={running} rid={rid} />
              </Card>
            )}

            {response && (
              <div style={{ marginBottom: 16 }}>
                <Space wrap>
                  <Statistic
                    title="用例数" value={cases.length}
                    suffix="条" style={{ marginRight: 32 }}
                  />
                  <Statistic
                    title="质量评分" value={response.score ?? '—'}
                    style={{ marginRight: 32 }}
                  />
                  <Statistic
                    title="生成轮次" value={response.quality_attempts}
                    suffix="轮" style={{ marginRight: 32 }}
                  />
                  {response.degraded && <Tag color="orange">护栏降级</Tag>}
                  {response.needs_confirmation && <Tag color="red">待人工确认</Tag>}
                </Space>
              </div>
            )}

            <Card
              size="small"
              title={
                <Space>
                  <span>用例表格</span>
                  <Button size="small" onClick={() => setEditable((v) => !v)}>
                    {editable ? '退出编辑' : '编辑用例'}
                  </Button>
                  {canExport && (
                    <Space size={4}>
                      <Button
                        size="small" icon={<DownloadOutlined />}
                        onClick={() => handleExport('csv')}
                      >CSV</Button>
                      <Button
                        size="small" icon={<DownloadOutlined />}
                        onClick={() => handleExport('json')}
                      >JSON</Button>
                    </Space>
                  )}
                </Space>
              }
            >
              <CaseTable
                cases={cases}
                highRiskIds={response?.high_risk_ids ?? []}
                editable={editable}
                selectedIds={selectedIds}
                onSelectionChange={setSelectedIds}
                onCaseChange={handleCaseChange}
              />
            </Card>
          </Content>

          <Sider width={280} theme="light" style={{ borderLeft: '1px solid #f0f0f0', padding: 16 }}>
            <Typography.Text strong>会话历史</Typography.Text>
            <Paragraph type="secondary" style={{ fontSize: 12, marginTop: 4 }}>
              变更事件（新增/删除/更新/恢复）
            </Paragraph>
            <HistorySidebar events={history} sessionId={sessionId || null} />
          </Sider>
        </Layout>

        <Modal
          title={<span><CheckCircleOutlined /> 草稿待确认（含 P0 高风险用例）</span>}
          open={draftModal}
          onCancel={() => setDraftModal(false)}
          footer={[
            <Button key="reject" danger onClick={() => handleConfirm('reject')}>驳回</Button>,
            <Button key="approve" type="primary" onClick={() => handleConfirm('approve')}>
              {draftDirty ? '保存修改并定稿' : '确认定稿'}
            </Button>,
          ]}
        >
          <Descriptions size="small" column={1} bordered>
            <Descriptions.Item label="草稿 ID">
              <code>{response?.draft_id ?? pendingDraft?.draft_id}</code>
            </Descriptions.Item>
            <Descriptions.Item label="高风险用例">
              {(response?.high_risk_ids ?? pendingDraft?.high_risk_ids)?.join('、') || '—'}
            </Descriptions.Item>
            <Descriptions.Item label="用例数">{cases.length}</Descriptions.Item>
          </Descriptions>
          <Paragraph type="secondary" style={{ marginTop: 12, fontSize: 12 }}>
            确认后用例写入会话历史；驳回则不写入，且表格会清空。
            关闭此窗口后仍可「编辑用例」，再点页面上的「继续确认」回来；有修改时会按 edit 定稿。
          </Paragraph>
        </Modal>
      </Layout>
    </ConfigProvider>
  );
}
