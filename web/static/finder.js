import {$, el, action, api} from './ui.js';
import {state} from './state.js';
import {icon} from './icons.js';
import {highlight, searchPattern, fold} from './highlight.js';
import {labelNote} from './note-labels.js';

const groups = {papers: ['论文原文', 'paper'], turns: ['历史问答', 'chat'], notes: ['笔记', 'note']};

export function createFinder({selectSession, openPaper, searchNotes}) {
  const finder = $('finder'), input = $('finder-query'), results = $('matches');
  const tabs = [...$('finder-kinds').querySelectorAll('button')];
  let kind = 'all', timer, controller, openFirst = false;

  function stop() {
    clearTimeout(timer);
    controller?.abort();
    openFirst = false;
  }
  function choose(fn) {
    return action(() => {
      finder.close();
      return fn();
    });
  }
  function showTitles(text) {
    const query = fold(text), pattern = searchPattern(text);
    for (const [type, label, rows, handler] of [
      ['papers', '论文', state.papers, openPaper],
      ['turns', '会话', state.sessions, s => selectSession(s.id)]
    ]) {
      if (kind !== 'all' && kind !== type) continue;
      const items = rows.filter(r => fold(r.title).includes(query));
      if (!items.length) continue;
      results.append(el('h3', '', label + ' · ' + items.length));
      const group = el('div');
      const more = el('button', 'text-link', '显示更多' + label);
      group.append(more);
      function nextPage() {
        const offset = group.childElementCount - 1;
        for (const row of items.slice(offset, offset + (text ? 3 : 12))) {
          const button = el('button');
          highlight(button,row.title,pattern);
          button.prepend(icon(groups[type][1]));
          button.onclick = choose(() => handler(row));
          group.insertBefore(button, more);
        }
        if (offset) group.children[offset].focus();
        if (group.childElementCount > items.length) more.remove();
      }
      more.onclick = nextPage;
      nextPage();
      results.append(group);
    }
  }

  function resultButton(type, item, text, pattern) {
    const button = el('button', 'finder-hit');
    const copy = el('span'), title = el('strong'), snippet = el('small');
    highlight(title, item.title, pattern);
    highlight(snippet, item.snippet, pattern);
    copy.append(title);
    if (item.snippet && item.snippet !== item.title) copy.append(snippet);
    if (type === 'notes') copy.append(labelNote(button, item));
    button.append(icon(groups[type][1]), copy);
    button.onclick = choose(async () => {
      if (type === 'turns') {
        if (!$('reader').hidden) $('close-reader').click();
        return selectSession(item.session_id, item.job_id);
      }
      const paper = state.papers.find(p => p.id === item.paper_id);
      if (type === 'notes') {
        if (!paper?.has_original || !item.can_locate) return searchNotes(text, item);
        return openPaper(paper, {noteId: item.note_id});
      }
      return openPaper(paper || {id: item.paper_id, title: item.title}, {findText: text});
    });
    return button;
  }

  async function lookup(text, type, offset, signal) {
    return api('/api/search', {
      method: 'POST', signal,
      body: JSON.stringify({q: text, kind: type, offset, limit: type === 'all' ? 3 : 12})
    });
  }

  function section(type, data, text, signal) {
    const group = el('section', 'finder-section');
    group.dataset.kind = type;
    const pattern = searchPattern(text);
    const more = el('button', 'text-link', '显示更多' + groups[type][0]);
    group.append(el('h3', '', groups[type][0]), more);
    let offset = 0;
    function append(batch) {
      const buttons = batch.items.map(row => resultButton(type, row, text, pattern));
      more.before(...buttons);
      if (offset) buttons[0]?.focus();
      offset += buttons.length;
      more.hidden = !batch.more;
    }
    append(data);
    more.onclick = action(async () => {
      more.disabled = true;
      try {
        const next = await lookup(text, type, offset, signal);
        if (!signal.aborted) append(next[type]);
      } catch (error) {
        if (!signal.aborted) more.textContent = '加载失败，点击重试';
      } finally { more.disabled = false; }
    });
    return group;
  }

  function search() {
    stop();
    const text = input.value.trim();
    results.replaceChildren();
    results.scrollTop = 0;
    for (const tab of tabs) tab.setAttribute('aria-pressed', String(tab.dataset.kind === kind));
    showTitles(text);
    if (!text) {
      if (!results.children.length) results.append(el('p', 'empty', '输入关键词搜索本地内容。'));
      return;
    }
    const local = el('div');
    local.setAttribute('role', 'status');
    local.append(el('p', 'empty', '正在查找本地内容…'));
    results.append(local);
    if (kind !== 'turns' && kind !== 'papers') {
      const link = el('button', 'find-notes', '在笔记中搜索“' + text + '”');
      link.prepend(icon('note'));
      link.onclick = choose(() => searchNotes(text));
      results.append(link);
    }
    controller = new AbortController();
    const {signal} = controller;
    timer = setTimeout(async () => {
      try {
        const data = await lookup(text, kind, 0, signal);
        if (signal.aborted || !finder.open) return;
        const sections = Object.entries(data).filter(([, group]) => group.items.length)
          .map(([type, group]) => section(type, group, text, signal));
        local.replaceChildren(...sections);
        if (!sections.length && !local.previousElementSibling) {
          local.append(el('p', 'empty', '没有匹配的内容，试试其他关键词。'));
        }
        if (openFirst) local.querySelector('.finder-hit')?.click();
      } catch (error) {
        if (!signal.aborted) local.replaceChildren(el('p', 'empty', '暂时无法搜索，请重新输入。'));
      }
    }, 180);
  }
  function showFinder() {
    if (document.querySelector('dialog[open]') || $('workspace').inert) return;
    $('session-metrics').open = false;
    input.value = '';
    kind = 'all';
    search();
    finder.showModal();
    input.focus();
  }
  for (const tab of tabs) tab.onclick = () => { kind = tab.dataset.kind; search(); input.focus(); };
  $('search-all').querySelector('kbd').textContent = /Mac/.test(navigator.platform) ? '⌘ K' : 'Ctrl K';
  $('search-all').onclick = showFinder;
  input.oninput = event => { if (!event.isComposing) search(); };
  input.oncompositionend = search;
  $('close-finder').onclick = () => finder.close();
  finder.onclose = stop;
  finder.onkeydown = event => {
    if (event.isComposing) return;
    const items = [input, ...results.querySelectorAll('button:not([hidden]):enabled')];
    if (event.key === 'Enter' && event.target === input) {
      event.preventDefault();
      if (items[1] && !items[1].classList.contains('find-notes')) items[1].click();
      else openFirst = true;
    }
    if (!['ArrowDown', 'ArrowUp'].includes(event.key)) return;
    event.preventDefault();
    const i = items.indexOf(event.target) + (event.key === 'ArrowDown' ? 1 : -1);
    items[(i + items.length) % items.length].focus();
  };
  return showFinder;
}
