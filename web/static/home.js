import {$, el, api, action} from './ui.js';
import {state, read, write, workspaceKey, paperScope, searchable} from './state.js';
import {icon} from './icons.js';

function recentReads() {
  try {
    const saved = JSON.parse(read(workspaceKey('reading')) || '[]');
    return saved.filter(r => r && Number.isInteger(r.page) && r.page > 0).slice(0, 3);
  } catch { return []; }
}

export function rememberRead(id, version, page) {
  if (!state.workspaceId) return;
  const rows = recentReads().filter(r => r.id !== id);
  write(workspaceKey('reading'), JSON.stringify([{id, version, page}, ...rows].slice(0, 3)));
}

function shortTitle(paper) {
  const title = paper.title.split(/[:：]/, 1)[0].trim() || paper.title;
  return Array.from(title).length > 20 ? Array.from(title).slice(0, 18).join('') + '…' : title;
}

function entry(symbol, title, subtitle, select) {
  const button = el('button', 'activity-item');
  const badge = el('span', 'activity-icon');
  badge.append(icon(symbol));
  const copy = el('span');
  copy.append(el('strong', '', title), el('small', '', subtitle));
  button.append(badge, copy, icon('arrow'));
  button.title = title;
  button.onclick = action(select);
  return button;
}

export function createHome({openPaper, selectSession, insert}) {
  const library = () => $('show-library').click();
  $('all-papers').onclick = $('corpus-status').onclick = library;
  let revision = 0;
  function papers() {
    const ids = paperScope();
    const selected = ids && new Set(ids);
    const available = selected ? state.papers.filter(p => selected.has(p.id)) : state.papers;
    const lookup = id => available.find(p => p.id === id);
    const history = recentReads().filter(r => lookup(r.id)?.has_original);
    const recent = history.map(r => lookup(r.id));
    const indexed = [...new Set([...recent, ...available])].filter(
      p => searchable(p) && p.title.trim()
    );
    const [first, second] = indexed;
    document.querySelector('.welcome h2').textContent = ids ? '想了解哪些内容？' : '今天想研究什么？';
    $('welcome-hint').textContent = ids ? '本会话只查所选原文，追问时沿用相同范围。' : first ? '从论文库查找依据，沿着引用回到原文。'
      : state.papers.length ? '更新论文库索引后，就可以围绕原文提问。' : '导入第一篇论文，开始阅读、提问和做笔记。';
    const suggestions = $('suggestions');
    suggestions.replaceChildren();
    function suggest(symbol, label, text) {
      if (text.length > $('question').maxLength) return;
      const button = el('button');
      button.append(icon(symbol), el('span', '', label));
      button.dataset.question = button.title = text;
      button.onclick = () => insert(text);
      suggestions.append(button);
    }
    if (first) {
      suggest('paper', `主要贡献 · ${shortTitle(first)}`, `《${first.title}》的主要贡献是什么？`);
      if (second) suggest('compare', `比较方法 · ${shortTitle(first)} 和 ${shortTitle(second)}`,
        `比较《${first.title}》和《${second.title}》的研究方法。`);
      else suggest('chart', `实验设计 · ${shortTitle(first)}`, `《${first.title}》做了哪些实验？`);
    } else if (state.papers.length) {
      const button = el('button', '', '管理检索索引');
      button.prepend(icon('books'));
      button.onclick = library;
      suggestions.append(button);
    }
    suggestions.hidden = !suggestions.children.length;
    $('all-papers').hidden = !state.papers.length;
    $('all-papers').textContent = ids ? '换论文 ↗' : '全部论文 ↗';
    $('all-papers').onclick = ids ? () => $('change-scope').click() : library;
    $('reading-heading').replaceChildren(icon(!ids && history.length ? 'clock' : 'books'), ids ? '已选论文' : history.length ? '最近阅读' : '论文库');
    const list = $('recent-papers');
    list.replaceChildren();
    for (const paper of ids ? available : history.length ? recent : available.slice(0, 3)) {
      const saved = history.find(r => r.id === paper.id);
      const meta = [paper.format.toUpperCase(), saved ? '第 ' + saved.page + ' 页'
        : indexed.includes(paper) ? '已加入检索' : paper.has_original ? '未加入检索' : '查看来源'];
      list.append(entry('paper', paper.title, meta.filter(Boolean).join(' · '),
        () => openPaper(paper, {resume: saved})));
    }
    if (!list.children.length && !ids) list.append(entry('plus', '导入第一篇论文', '支持 PDF、Markdown 和 TXT', library));
  }

  function resume() {
    const last = read(workspaceKey('last'));
    const eligible = s => !s.archived && s.id !== state.sessionId && s.title !== '新会话';
    const session = state.sessions.find(s => s.id === last && eligible(s)) || state.sessions.find(eligible);
    const button = $('resume');
    button.hidden = !session || !!paperScope();
    if (!session) return;
    button.replaceChildren(icon('chat'), '继续上次会话', el('span', '', session.title), icon('arrow'));
    button.onclick = action(() => selectSession(session.id));
  }

  async function notes() {
    const request = ++revision;
    const list = $('recent-notes');
    let rows;
    try { rows = await api('/api/notes/recent'); }
    catch {
      if (request === revision) list.replaceChildren(el('p', 'empty', '暂时无法读取笔记。'));
      return;
    }
    if (request !== revision) return;
    list.replaceChildren();
    for (const row of rows) {
      const paper = state.papers.find(p => p.id === row.paper_id);
      if (paper) list.append(entry('note', row.text, `第 ${row.page} 页 · ${paper.title}`,
        () => openPaper(paper, {noteId: row.id})));
    }
    if (!list.children.length) {
      const empty = el('div', 'empty-notes');
      empty.append(icon('bookmark'), el('strong', '', '还没有笔记'), el('span', '', '选中原文划线批注，或从回答的引用保存笔记。'));
      list.append(empty);
    }
  }
  function refresh() {
    if (!$('chat-view').classList.contains('is-home') || state.activeView !== 'chat') return;
    papers();
    resume();
    if (paperScope()) revision++;
    else notes();
  }
  return {refresh, resume};
}
