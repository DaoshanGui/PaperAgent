import {$, el, notify, api, action} from './ui.js';
import {state, pending, stablePrefix} from './state.js';
import {watchJob, cancelButton} from './jobs.js';

export function createChat({setView, openReference, showProfile, profileChanged, refreshLibrary}) {
  let turns = [];
  let submitting = false;
  let changingSession = true;
  let conversationRequest = 0;
  const liveStreams = new Map();
  const welcome = $('conversation').innerHTML;
  const statusNames = {ok: '完成', skipped: '跳过', degraded: '未完成', error: '失败'};
  const tokenNumber = (value) => value == null ? '未返回' : value.toLocaleString('zh-CN');
  const stageNames = {Guardrails: '理解问题范围', NLU: '整理问题', Reflect: '检查依据',
    Generate: '生成回答', Grounding: '核对论断', Memory: '压缩记忆'};

  async function loadSessions() {
    const sessions = await api('/api/sessions');
    $('session-list').replaceChildren(...sessions.map((s) => {
      const item = el('li');
      const button = el('button', s.id === state.sessionId ? 'selected' : '', s.title);
      button.title = s.title;
      button.onclick = action(() => selectSession(s.id));
      item.append(button);
      return item;
    }));
    return sessions;
  }
  async function selectSession(id) {
    closeStreams();
    changingSession = true;
    updateComposer();
    state.sessionId = id;
    localStorage.setItem('paperagent-session', id);
    turns = [];
    renderSessionMetrics(null);
    $('question').value = '';
    setView('chat');
    try { await Promise.all([loadConversation(true), loadSessions()]); }
    finally { if (state.sessionId === id) { changingSession = false; updateComposer(); } }
  }
  async function newSession() {
    changingSession = true;
    updateComposer();
    try {
      const session = await api('/api/sessions', {method: 'POST'});
      await selectSession(session.id);
      $('question').focus();
    } finally { changingSession = false; updateComposer(); }
  }
  function updateComposer() {
    const busy = changingSession || submitting || turns.some(pending);
    $('send').disabled = busy;
    $('question').disabled = busy;
    $('online-enabled').disabled = busy;
    $('composer-hint').textContent = changingSession ? '正在打开会话…' : busy ? '正在处理本轮问题，完成后可继续追问。' : 'Enter 发送 · Shift + Enter 换行';
  }
  function metric(label, value) {
    const item = el('div', 'metric');
    item.append(el('span', '', label), el('strong', '', value));
    return item;
  }
  function renderSessionMetrics(metrics) {
    $('session-metrics').hidden = !metrics;
    if (!metrics) return;
    const {usage, context} = metrics;
    $('session-metrics-summary').textContent = `会话已记录 ${tokenNumber(usage.total_tokens)} Token · 续问上下文约 ${tokenNumber(context.estimated_tokens)} Token`;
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
    content.replaceChildren(grid,
      el('p', 'metrics-note', `上下文预算 ${tokenNumber(context.limit)} Token。最近 ${context.recent_messages} 条消息约 ${tokenNumber(context.history_tokens)} Token。${memory}。`),
      el('p', 'metrics-note', '上下文按文字长度估算，不含下一轮的新问题、阶段提示词和待检索的论文片段。统计在每轮结束后更新。'));
    if (usage.unreported_calls) content.append(el('p', 'metrics-note', `${usage.unreported_calls} 次调用未返回用量，累计 Token 仅包含已返回的数据。`));
    if (usage.untracked_turns) content.append(el('p', 'metrics-note', `${usage.untracked_turns} 轮历史记录没有调用明细，累计值保留已有记录。`));
  }
  function renderUsage(usage) {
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
  function renderTrace(trace) {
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
  function renderTurn(turn) {
    const article = el('article', 'turn');
    article.dataset.jobId = turn.id;
    article.append(el('div', 'question', turn.question), el('div', 'answer-label', 'PAPERAGENT'));
    if (turn.online_enabled) article.append(el('small', 'turn-mode', '联网模式 · arXiv'));
    if (pending(turn)) {
      article.setAttribute('aria-busy', 'true');
      const acknowledgement = el('p', 'live-acknowledgement');
      acknowledgement.hidden = true;
      const progress = el('details', 'live-progress');
      progress.open = turn.online_enabled;
      const current = el('summary', 'live-current', turn.status === 'queued' ? '已排队，等待开始处理' : '正在处理问题');
      current.setAttribute('role', 'status');
      progress.append(current, el('ol', 'live-steps'));
      const answer = el('div', 'answer live-answer');
      answer.hidden = true;
      // Announce step changes rather than re-reading the entire answer for every token.
      answer.setAttribute('aria-live', 'off');
      const draft = el('small', 'draft-label', '生成中 · 草稿尚未核验');
      draft.hidden = true;
      article.append(acknowledgement, progress, draft, answer, cancelButton(turn, () => loadConversation()));
    } else if (turn.status !== 'completed') {
      article.append(el('p', 'error', turn.error));
    } else {
      const result = turn.result;
      const answer = el('div', 'answer');
      answer.innerHTML = result.answer_html;
      for (const citation of answer.querySelectorAll('[data-reference]')) {
        const ref = result.references.find(r => String(r.number) === citation.dataset.reference);
        if (!ref) continue;
        const instance = result.citations?.find(c => String(c.id) === citation.dataset.citation && c.number === ref.number);
        const target = instance || {precision: 'paper'};
        citation.onclick = action(() => openReference(ref, target));
        if (ref.has_original && instance?.precision === 'span') {
          const save = el('button', 'save-citation', '存笔记');
          save.title = '保存这条结论和对应原文';
          save.onclick = action(() => openReference(ref, instance, turn.id));
          citation.after(save);
        }
      }
      article.append(answer);
      const profileStage = result.trace?.stages.find(s => s.name === '个人档案');
      if (profileStage) {
        const shortcut = el('button', 'profile-shortcut', result.trace.stages.length === 1 ? '打开个人档案 ↗' : profileStage.summary + ' 查看档案 ↗');
        shortcut.onclick = action(showProfile);
        article.append(shortcut);
      }
      if (result.references.length) {
        const references = el('div', 'references');
        references.append(el('h3', '', '参考文献'));
        for (const ref of result.references) {
          const button = el('button', 'reference', `[${ref.number}] ${ref.title}`);
          button.append(el('small', '', [ref.venue, ref.published, ref.has_original ? '查看原文 ↗' : '查看来源 ↗'].filter(Boolean).join(' · ')));
          button.onclick = action(() => openReference(ref));
          references.append(button);
        }
        article.append(references);
      }
      article.append(renderUsage(result.usage), renderTrace(result.trace));
    }
    return article;
  }
  function closeStreams() {
    for (const stream of liveStreams.values()) stream.close();
    liveStreams.clear();
  }
  function showLiveSnapshot(id, value) {
    const article = $('conversation').querySelector(`[data-job-id="${id}"]`);
    const answer = article?.querySelector('.live-answer');
    if (!answer) return;
    const conversation = $('conversation');
    const atBottom = conversation.scrollHeight - conversation.scrollTop - conversation.clientHeight < 100;
    const acknowledgement = article.querySelector('.live-acknowledgement');
    acknowledgement.textContent = value.acknowledgement;
    acknowledgement.hidden = !value.acknowledgement;
    const current = value.progress.at(-1);
    if (current) article.querySelector('.live-current').textContent = current.message;
    const steps = article.querySelector('.live-steps');
    if (steps.children.length !== value.progress.length) {
      steps.replaceChildren(...value.progress.map((step) => {
        const item = el('li');
        item.append(el('span', '', step.message), el('small', '', `${(step.elapsed_ms / 1000).toFixed(1)}s`));
        return item;
      }));
    }
    if (answer.innerHTML !== value.answer_html) answer.innerHTML = value.answer_html;
    article.querySelector('.draft-label').hidden = value.answer_state !== 'draft' || !value.answer_html;
    answer.hidden = !value.answer_html;
    if (atBottom) conversation.scrollTop = conversation.scrollHeight;
  }

  function syncStreams() {
    // Only the first chat can run. Leave connections free for navigation and cancellation.
    const jobs = turns.filter(pending).slice(0, 1);
    $('conversation').classList.toggle('is-streaming', jobs.length > 0);
    for (const [id, stream] of liveStreams) {
      if (!jobs.some(job => job.id === id)) { stream.close(); liveStreams.delete(id); }
    }
    for (const job of jobs) {
      if (liveStreams.has(job.id)) continue;
      liveStreams.set(job.id, watchJob(job.id, async () => {
        await loadConversation();
        await loadSessions();
        if (job.online_enabled) await refreshLibrary();
      }, snapshot => showLiveSnapshot(job.id, snapshot)));
    }
  }

  async function loadConversation(initial = false) {
    if (!state.sessionId) return;
    const selected = state.sessionId;
    const request = ++conversationRequest;
    const count = initial ? 0 : stablePrefix(turns);
    const cursor = count ? turns[count - 1].id : '';
    const data = await api('/api/sessions/' + selected + (initial ? '' : '?after=' + cursor));
    if (selected !== state.sessionId || request !== conversationRequest) return;
    const list = $('conversation');
    const atBottom = list.scrollHeight - list.scrollTop - list.clientHeight < 100;
    const old = turns.slice(count);
    if (initial || !turns.length) list.replaceChildren();
    for (const [index, job] of data.turns.entries()) {
      const prior = old[index];
      if (prior && prior.id === job.id &&
          (prior.status === job.status || (pending(prior) && pending(job)))) continue;
      const node = renderTurn(job);
      const current = list.children[count + index];
      if (current) current.replaceWith(node);
      else list.append(node);
    }
    turns.length = count;
    for (const turn of data.turns) turns.push(turn);
    if (!turns.length) list.innerHTML = welcome;
    if (initial || atBottom) list.scrollTop = list.scrollHeight;
    renderSessionMetrics(data.metrics);
    syncStreams();
    updateComposer();
    if (!initial && data.turns.some(t => t.result?.trace?.stages.some(s => s.name === '个人档案'))) {
      await profileChanged();
    }
  }
  async function sendQuestion(event) {
    event.preventDefault();
    const question = $('question').value.trim();
    if (!question || changingSession || submitting || turns.some(pending)) return;
    notify();
    submitting = true;
    updateComposer();
    try {
      if (!state.sessionId) await newSession();
      const selected = state.sessionId;
      const job = await api(`/api/sessions/${state.sessionId}/messages`, {method: 'POST', body: JSON.stringify({question, online_enabled: $('online-enabled').checked})});
      if (selected !== state.sessionId) return;
      $('question').value = '';
      if (pending(job)) {
        // Show the returned job immediately. Its terminal event fetches the full delta.
        const list = $('conversation');
        if (!turns.length) list.replaceChildren();
        turns.push(job);
        list.append(renderTurn(job));
        syncStreams();
      } else {
        await loadConversation();
        await loadSessions();
        if (job.online_enabled) await refreshLibrary();
      }
      $('conversation').scrollTop = $('conversation').scrollHeight;
    } finally {
      submitting = false;
      updateComposer();
    }
  }
  $('new-session').onclick = action(newSession);
  $('delete-session').onclick = action(async () => {
    if (!state.sessionId || !confirm('删除这个会话及其回答记录？论文文件会保留。')) return;
    await api(`/api/sessions/${state.sessionId}`, {method: 'DELETE'});
    closeStreams();
    state.sessionId = null;
    localStorage.removeItem('paperagent-session');
    turns = [];
    const sessions = await loadSessions();
    if (sessions.length) await selectSession(sessions[0].id);
    else { $('conversation').innerHTML = welcome; renderSessionMetrics(null); setView('chat'); updateComposer(); }
  });
  $('show-chat').onclick = () => setView('chat');
  $('composer').onsubmit = action(sendQuestion);
  $('question').onkeydown = (event) => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      $('composer').requestSubmit();
    }
  };
  $('conversation').addEventListener('click', (event) => {
    const button = event.target.closest('[data-question]');
    if (button) { $('question').value = button.dataset.question; $('question').focus(); }
  });
  function setOnlineMode(enabled) {
    $('online-enabled').checked = enabled;
    $('mode-label').textContent = enabled ? '联网模式 · arXiv' : '本地模式';
    localStorage.setItem('paperagent-online', String(enabled));
  }
  setOnlineMode(localStorage.getItem('paperagent-online') === 'true');
  $('online-enabled').onchange = () => setOnlineMode($('online-enabled').checked);
  updateComposer();
  async function start() {
    try {
      const sessions = await loadSessions();
      if (!sessions.some(s => s.id === state.sessionId)) state.sessionId = sessions[0]?.id || null;
      if (state.sessionId) await selectSession(state.sessionId);
      else {
        closeStreams();
        turns = [];
        $('conversation').innerHTML = welcome;
        renderSessionMetrics(null);
        setView('chat');
      }
    } finally { changingSession = false; updateComposer(); }
  }

  window.addEventListener('focus', action(async () => {
    if (state.activeView === 'chat' && state.sessionId && !changingSession && !submitting) {
      try { await loadConversation(); }
      catch (error) { if (error.status === 404) await start(); else throw error; }
    }
  }));
  return {start};
}
