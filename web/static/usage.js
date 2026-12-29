import {$, el} from './ui.js';
import {state} from './state.js';

const statusNames = {ok: '完成', skipped: '跳过', degraded: '未完成', error: '失败'};
const tokenNumber = (value) => value == null ? '未返回' : value.toLocaleString('zh-CN');
const stageNames = {Guardrails: '理解问题范围', NLU: '整理问题', Reflect: '检查依据',
  Generate: '生成回答', Grounding: '核对论断', Memory: '压缩记忆'};

function metric(label, value) {
  const item = el('div', 'metric');
  item.append(el('span', '', label), el('strong', '', value));
  return item;
}
export function renderSessionMetrics(metrics) {
  $('session-metrics').hidden = !metrics || state.activeView !== 'chat';
  if (!metrics) {
    $('session-metrics-content').replaceChildren();
    return;
  }
  const {usage, context} = metrics;
  const summary = $('session-metrics-summary');
  const warning = ['blocked', 'previous', 'empty'].includes(context.recovery) || context.memory_unavailable;
  summary.classList.toggle('warning', warning);
  summary.lastChild.textContent = warning ? '检查会话记忆' : '会话用量';
  const grid = el('div', 'metrics-grid');
  grid.append(metric('累计输入 Token', tokenNumber(usage.input_tokens)),
    metric('累计输出 Token', tokenNumber(usage.output_tokens)),
    metric('已记录模型调用', `${tokenNumber(usage.call_count)} 次`));
  const memory = context.recovery === 'blocked' ? '会话记录不完整，已暂停写入并保留原始数据'
    : context.recovery === 'previous' ? '已回退到上一份完整的研究记忆，原始对话仍保留'
    : context.recovery === 'empty' ? '没有可用的记忆快照，原始对话仍保留'
    : context.memory_unavailable ? '旧会话记忆无法读取，续问时会单独保留原数据'
    : context.memory_mode === 'off' ? '会话记忆已关闭'
    : `会话记忆约 ${tokenNumber(context.memory_tokens)} Token${context.memory_budget ? `，压缩阈值 ${tokenNumber(context.memory_budget)} Token` : ''}`;
  const content = $('session-metrics-content');
  content.replaceChildren(
    el('strong', '', `会话已记录 ${tokenNumber(usage.total_tokens)} Token · 续问上下文约 ${tokenNumber(context.estimated_tokens)} Token`),
    grid,
    el('p', 'metrics-note', `上下文预算 ${tokenNumber(context.limit)} Token。最近 ${context.recent_messages} 条消息约 ${tokenNumber(context.history_tokens)} Token。${memory}。`),
    el('p', 'metrics-note', '上下文按文字长度估算，不含下一轮的新问题、阶段提示词和待检索的论文片段。统计在每轮结束后更新。'));
  if (usage.unreported_calls) content.append(el('p', 'metrics-note', `${usage.unreported_calls} 次调用未返回用量，累计 Token 仅包含已返回的数据。`));
  if (usage.untracked_turns) content.append(el('p', 'metrics-note', `${usage.untracked_turns} 轮历史记录没有调用明细，累计值保留已有记录。`));
}
export function renderUsage(usage) {
  if (!usage) return el('p', 'metrics-note', '本轮未保存 API 用量明细。');
  const panel = el('details', 'usage');
  const label = usage.reported_calls < usage.call_count ? '已记录' : '本轮';
  const summary = usage.call_count ? `${label}输入 ${tokenNumber(usage.input_tokens)} · 输出 ${tokenNumber(usage.output_tokens)} Token · 模型调用 ${usage.call_count} 次`
    : '本轮未调用模型 · 0 Token';
  panel.append(el('summary', '', summary));
  const grid = el('div', 'metrics-grid');
  grid.append(metric('本轮已记录总用量', `${tokenNumber(usage.total_tokens)} Token`),
    metric('单次最长输入', `${usage.peak_input_estimated ? '约 ' : ''}${tokenNumber(usage.peak_input_tokens)} Token`));
  panel.append(grid, el('p', 'metrics-note', '用量包含各阶段及修复请求。单次最长输入包含该次调用的提示词、对话和依据。'));
  if (usage.peak_input_estimated) panel.append(el('p', 'metrics-note', `${usage.call_count - usage.reported_calls} 次调用未返回用量；这些请求的输入长度按文字估算，不计入 API Token 合计。`));
  if (usage.calls.length) {
    const scroll = el('div', 'usage-table-wrap');
    const table = el('table', 'usage-table');
    const head = el('thead');
    const headings = el('tr');
    for (const title of ['调用', '输入 Token', '输出 Token']) headings.append(el('th', '', title));
    head.append(headings);
    const body = el('tbody');
    usage.calls.forEach((call, index) => {
      const row = el('tr');
      row.append(el('td', '', `${index + 1}. ${stageNames[call.stage] || call.stage}${call.status === 'error' ? '（失败）' : ''}`),
        el('td', '', tokenNumber(call.input_tokens)), el('td', '', tokenNumber(call.output_tokens)));
      row.title = call.model;
      body.append(row);
    });
    table.append(head, body);
    scroll.append(table);
    panel.append(scroll);
  }
  return panel;
}
export function renderTrace(trace) {
  const panel = el('details', 'trace');
  panel.append(el('summary', '', `查看回答过程 · ${(trace.duration_ms / 1000).toFixed(1)} 秒${trace.status !== 'ok' ? ' · 部分步骤未完成' : ''}`));
  const stages = el('ol', 'stages');
  for (const stage of trace.stages) {
    const row = el('li');
    const heading = el('div', 'stage-head');
    heading.append(el('strong', '', stage.name + (stage.attempt > 1 ? ` · 第 ${stage.attempt} 次` : '')),
      el('span', '', `${statusNames[stage.status] || stage.status} · ${(stage.duration_ms / 1000).toFixed(1)}s`));
    row.append(heading, el('p', stage.status === 'error' ? 'error' : '', stage.summary));
    if (stage.details.length) {
      const details = el('dl');
      for (const field of stage.details) details.append(el('dt', '', field.label), el('dd', '', field.value));
      row.append(details);
    }
    stages.append(row);
  }
  panel.append(stages);
  return panel;
}
