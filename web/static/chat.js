import {$, el, notify, api, action} from './ui.js';
import {state, read, write, workspaceKey, pending, stablePrefix, paperScope, searchable} from './state.js';
import {watchJob, cancelButton} from './jobs.js';
import {renderSessionMetrics, renderUsage, renderTrace} from './usage.js';
import {createComposer} from './composer.js';
import {createHome} from './home.js';
import {renderAnswer} from './answer.js';
import {icon} from './icons.js';

export function createChat({setView, openPaper, openReference, showProfile, profileChanged, refreshLibrary, choose}) {
  let turns = [];
  let submitting = false;
  let changingSession = true;
  let conversationRequest = 0, sessionRequest = 0;
  const liveStreams = new Map();
  const composer = createComposer();
  const home = createHome({openPaper, selectSession, insert: composer.insert});

  let unavailable = false;
  function updateComposer() {
    composer.update({changing: changingSession, submitting, pending: turns.some(pending), unavailable});
  }
  function renderScope() {
    const ids = paperScope();
    $('scope-bar').hidden = !ids;
    $('chat-view').classList.toggle('scoped', !!ids);
    unavailable = false;
    if (!ids) return;
    const papers = new Map(state.papers.map(p => [p.id, p]));
    unavailable = !ids.length || ids.some(id => !searchable(papers.get(id)));
    const label = ids.length === 1 ? papers.get(ids[0])?.title : ids.length + ' 篇论文';
    $('scope-summary').textContent = unavailable ? '范围失效，请更新索引或换论文' : '仅查 · ' + label;
    $('scope-summary').classList.toggle('error', unavailable);
    $('scope-list').replaceChildren(...ids.map(id => {
      const paper = papers.get(id);
      const row = el('li');
      const title = (searchable(paper) ? '' : '不可检索 · ') + (paper?.title || id);
      if (!paper) row.textContent = title;
      else {
        const open = el('button', 'text-link', title);
        open.type = 'button';
        open.onclick = action(() => openPaper(paper));
        row.append(open);
      }
      return row;
    }));
  }
  function refreshPapers() {
    renderScope();
    updateComposer();
    home.refresh();
  }
  function showConversation() {
    const empty = !turns.length;
    $('chat-view').classList.toggle('is-home', empty);
    $('question').placeholder = !empty ? '继续追问…' : paperScope()
      ? '围绕所选论文提问…' : '提出问题，或比较几篇论文的研究方法…';
    composer.resize();
    if (empty) home.refresh();
  }
  let archived = false;
  $('archives').onclick = () => {
    archived = !archived;
    renderSessions();
  };
  $('edit-session').onclick = () => {
    const current = state.sessions.find(s => s.id === state.sessionId);
    if (!current) return;
    $('session-title').value = current.title;
    $('session-pin').checked = !!current.pinned;
    $('session-archive').checked = !!current.archived;
    $('session-settings').showModal();
  };
  $('session-edit').onsubmit = action(async event => {
    event.preventDefault();
    const title = $('session-title').value.trim();
    if (!title) return $('session-title').focus();
    const edit = {title, pinned: $('session-pin').checked, archived: $('session-archive').checked};
    await api('/api/sessions/' + state.sessionId, {method:'PATCH', body:JSON.stringify(edit)});
    $('session-settings').close();
    await loadSessions();
  });
  function renderSessions() {
    $('archives').textContent = archived ? '最近会话' : '已归档';
    $('list-heading').textContent = archived ? '已归档' : '最近会话';
    const visible = state.sessions.filter(s => !!s.archived === archived);
    $('session-list').replaceChildren(...visible.map(s => {
      const item = el('li');
      const selected = s.id === state.sessionId;
      const button = el('button', selected ? 'selected' : '');
      button.append(icon(s.paper_ids ? 'books' : 'chat'), el('span', '', (s.pinned ? '置顶 · ' : '') + s.title));
      if (s.paper_ids) button.append(el('small', 'scope-count', s.paper_ids.length + ' 篇'));
      button.title = s.title;
      if (!selected && composer.hasDraft(s.id)) button.append(el('small', 'has-draft', '草稿'));
      if (selected) button.setAttribute('aria-current', 'page');
      button.onclick = action(() => selectSession(s.id));
      item.append(button);
      return item;
    }));
    if (!visible.length) $('session-list').append(el('li', 'empty', archived ? '还没有归档的会话。' : '发送问题后，会话会显示在这里。'));
    const active = state.sessions.find(s => s.id === state.sessionId);
    if (active && state.activeView === 'chat') $('page-title').textContent = active.title;
    home.resume();
  }
  async function loadSessions() {
    const request = ++sessionRequest;
    const sessions = await api('/api/sessions');
    if (request !== sessionRequest) return;
    state.sessions = sessions;
    renderSessions();
  }
  function activate(id) {
    closeStreams();
    conversationRequest++;
    state.sessionId = id;
    $('scope-detail').open = false;
    renderScope();
    write(workspaceKey('session'), id || 'home');
    if (id && state.sessions.some(s => s.id === id && s.title !== '新会话')) write(workspaceKey('last'), id);
    turns = [];
    $('older-turns').hidden = true;
    $('chat-view').scrollTop = 0;
    $('conversation').replaceChildren();
    renderSessionMetrics(null);
    setView('chat');
    renderSessions();
    composer.restore();
    if (id) $('chat-view').classList.remove('is-home');
    else showConversation();
  }
  async function selectSession(id, jobId) {
    if (submitting || changingSession) return;
    changingSession = true;
    updateComposer();
    try {
      activate(id);
      if (id) await Promise.all([loadConversation(true, !!jobId), loadSessions()]);
      if (jobId && state.sessionId === id) {
        const turn = [...$('conversation').children].find(node => node.dataset.jobId === jobId);
        if (turn) {
          turn.classList.add('found-turn');
          turn.tabIndex = -1;
          turn.focus({preventScroll: true});
          turn.scrollIntoView({block: 'start'});
        }
      }
    } catch (error) {
      if (error.status !== 404) throw error;
      await start();
    } finally { changingSession = false; updateComposer(); }
  }
  async function createSession(moveDraft, ids) {
    const session = await api('/api/sessions', {method: 'POST',
      body: ids ? JSON.stringify({paper_ids: ids}) : undefined});
    sessionRequest++;
    state.sessions.unshift(session);
    if (moveDraft) composer.moveToSession(session.id);
    activate(session.id);
    if (!moveDraft) showConversation();
  }
  async function newSession(ids) {
    if (submitting || changingSession) throw new Error('请等待当前操作完成。');
    notify();
    changingSession = true;
    updateComposer();
    try { await createSession(false, ids); }
    finally { changingSession = false; updateComposer(); }
    $('question').focus();
  }

  function renderTurn(turn) {
    const article = el('article', 'turn');
    article.dataset.jobId = turn.id;
    article.append(el('div', 'question', turn.question), el('div', 'answer-label', 'PaperAgent'));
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
      article.append(renderAnswer(turn, openReference));
      const profileStage = result.trace?.stages.find(s => s.name === '个人档案');
      if (profileStage) {
        const shortcut = el('button', 'profile-shortcut', result.trace.stages.length === 1 ? '打开个人档案 ↗' : profileStage.summary + ' 查看档案 ↗');
        shortcut.onclick = action(showProfile);
        article.append(shortcut);
      }
      const details = el('details', 'answer-details');
      details.append(el('summary', '', '用量与回答过程'), renderUsage(result.usage), renderTrace(result.trace));
      article.append(details);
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

  $('older-turns').onclick = action(async () => {
    const id = state.sessionId, first = turns[0]?.id, button = $('older-turns');
    if (!id || !first || button.disabled) return;
    button.disabled = true;
    try {
      const data = await api('/api/sessions/' + id + '?limit=40&before=' + encodeURIComponent(first));
      if (state.sessionId !== id || first !== turns[0]?.id) return;
      const list = $('conversation'), top = list.scrollTop, height = list.scrollHeight;
      const nodes = data.turns.map(turn => renderTurn(turn));
      conversationRequest++;
      turns.unshift(...data.turns);
      list.prepend(...nodes);
      list.scrollTop = top + list.scrollHeight - height;
      button.hidden = !data.older;
    } finally { button.disabled = false; }
  });
  async function loadConversation(initial = false, jump = false) {
    if (!state.sessionId) return;
    const selected = state.sessionId;
    const request = ++conversationRequest;
    const count = initial ? 0 : stablePrefix(turns);
    const cursor = count ? turns[count - 1].id : '';
    const data = await api('/api/sessions/' + selected + (initial ? (jump ? '' : '?limit=40') : '?after=' + cursor));
    if (selected !== state.sessionId || request !== conversationRequest) return;
    const list = $('conversation');
    const atBottom = list.scrollHeight - list.scrollTop - list.clientHeight < 100;
    if (initial) $('older-turns').hidden = !data.older;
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
    if (initial || data.turns.length) showConversation();
    if (initial || atBottom) list.scrollTop = list.scrollHeight;
    renderSessionMetrics(turns.length || data.metrics?.context?.recovery === 'blocked' ? data.metrics : null);
    syncStreams();
    updateComposer();
    if (!initial && data.turns.some(t => t.result?.trace?.stages.some(s => s.name === '个人档案'))) {
      await profileChanged();
    }
  }
  async function sendQuestion(event) {
    event.preventDefault();
    const original = $('question').value;
    const question = original.trim();
    if (!question || unavailable || changingSession || submitting || turns.some(pending)) return;
    notify();
    submitting = true;
    updateComposer();
    try {
      if (!state.sessionId) await createSession(true);
      const selected = state.sessionId;
      const job = await api(`/api/sessions/${selected}/messages`, {
        method: 'POST', body: JSON.stringify({question, online_enabled: $('online-enabled').checked, paper_ids: paperScope()})
      });
      $('scope-detail').open = false;
      composer.clear(selected, original);
      write(workspaceKey('last'), selected);
      if (pending(job)) {
        // Show the returned job immediately. Its terminal event fetches the full delta.
        const list = $('conversation');
        turns.push(job);
        showConversation();
        list.append(renderTurn(job));
        syncStreams();
      } else {
        await loadConversation();
        await loadSessions();
        if (job.online_enabled) await refreshLibrary();
      }
      $('conversation').scrollTop = $('conversation').scrollHeight;
    } finally {
      if (!turns.length) showConversation();
      submitting = false;
      updateComposer();
    }
  }
  $('new-session').onclick = action(() => newSession());
  $('change-scope').onclick = () => choose(paperScope());
  $('leave-scope').onclick = action(() => selectSession(null));
  $('delete-session').onclick = action(async () => {
    const id = state.sessionId;
    if (!id || changingSession || submitting || !confirm('删除这个会话、草稿及其回答记录？论文文件会保留。')) return;
    changingSession = true;
    updateComposer();
    try {
      await api('/api/sessions/' + id, {method: 'DELETE'});
      composer.clear(id);
      state.sessions = state.sessions.filter(s => s.id !== id);
      activate(null);
      await loadSessions();
    } finally { changingSession = false; updateComposer(); }
  });
  $('show-chat').onclick = action(() => selectSession(null));
  document.querySelector('.brand').onclick = event => {
    event.preventDefault();
    $('show-chat').click();
  };
  $('composer').onsubmit = action(sendQuestion);
  updateComposer();
  async function start() {
    changingSession = true;
    updateComposer();
    try {
      await loadSessions();
      const saved = read(workspaceKey('session')) || read('paperagent-session');
      activate(state.sessions.some(s => s.id === saved) ? saved : null);
      if (state.sessionId) await loadConversation(true);
    } finally { changingSession = false; updateComposer(); }
  }

  window.addEventListener('focus', action(async () => {
    if (state.activeView === 'chat' && state.sessionId && !changingSession && !submitting) {
      try {
        await loadConversation();
        if (paperScope()) await refreshLibrary();
      }
      catch (error) { if (error.status === 404) await start(); else throw error; }
    }
  }));
  return {start, selectSession, newSession, refreshPapers, insert: composer.insert, home};
}
