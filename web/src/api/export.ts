/**
 * 13.3 导出：CSV / JSON。
 * CSV 关键：UTF-8 BOM（\uFEFF）——否则 Excel 打开中文全是乱码；
 * 字段内逗号/引号/换行按 RFC 4180 转义。JSON 导出的是完整 TestSuite，便于导入平台。
 */
import type { TestSuite } from '../types/api';

function csvCell(v: string): string {
  if (/[",\n\r]/.test(v)) return `"${v.replace(/"/g, '""')}"`;
  return v;
}

/** 列表字段先用「；」连接，再由 csvCell 对整格转义一次（逐项转义会留下裸引号） */
function list(v: string[]): string {
  return v.join('；');
}

export function exportCsv(suite: TestSuite, nameHint: string): void {
  const header = ['case_id', 'title', 'priority', 'preconditions', 'steps', 'expected_results', 'requirement_ref'];
  const rows = suite.cases.map((c) => [
    c.case_id, c.title, c.priority, list(c.preconditions),
    list(c.steps), list(c.expected_results), c.requirement_ref,
  ].map(csvCell).join(','));
  // 备注行放需求原文，便于平台导入时保留上下文。
  // 注意：转义必须包住整格（含前缀），否则需求里的逗号/换行会破坏 CSV 分列。
  const text = '\uFEFF' + [header.join(','), ...rows, '', csvCell(`# 需求：${suite.requirement}`)].join('\r\n');
  download(text, `cases_${safeName(nameHint)}.csv`, 'text/csv;charset=utf-8');
}

export function exportJson(suite: TestSuite, nameHint: string): void {
  download(JSON.stringify(suite, null, 2), `cases_${safeName(nameHint)}.json`, 'application/json;charset=utf-8');
}

function safeName(s: string): string {
  return s.replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 40) || 'suite';
}

function download(text: string, filename: string, mime: string): void {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}
