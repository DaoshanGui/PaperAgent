import {$, el, action} from './ui.js';
import {state, read, write} from './state.js';
import {icon} from './icons.js';

export function navigation({selectSession, openPaper, searchNotes}) {
  const compact = matchMedia('(max-width: 820px)');
  const split = matchMedia('(max-width: 1380px)');
  const overlay = () => compact.matches || (split.matches && !$('reader').hidden);
  let collapsed = read('paperagent-sidebar-collapsed') === 'true';

  function renderSidebar(show = false) {
    const floating = overlay();
    const visible = floating ? show : !collapsed;
    $('sidebar').hidden = !visible;
    $('sidebar').classList.toggle('drawer', floating);
    $('toggle-sidebar').setAttribute('aria-expanded', String(visible));
    $('toggle-sidebar').title = visible ? '收起导航' : '展开导航';
    $('scrim').hidden = !floating || !visible;
    const covered = !$('reader').hidden && (compact.matches || $('reader').classList.contains('expanded'));
    $('workspace').inert = covered || !$('scrim').hidden;
    $('reader').inert = !$('scrim').hidden;
    $('sidebar').inert = covered;
    if (!visible && $('sidebar').contains(document.activeElement)) $('toggle-sidebar').focus();
    if (visible && floating) $('close-menu').focus();
  }
  $('toggle-sidebar').onclick = () => {
    if (!overlay()) {
      collapsed = !collapsed;
      write('paperagent-sidebar-collapsed', String(collapsed));
    }
    renderSidebar($('sidebar').hidden);
  };
  const dismiss = () => renderSidebar();
  $('close-menu').onclick = $('scrim').onclick = dismiss;
  compact.onchange = split.onchange = dismiss;
  renderSidebar();

  const finder = $('finder'), input = $('finder-query');
  function search() {
    const query = input.value.trim().toLowerCase();
    const results = $('matches');
    results.replaceChildren();
    for (const [label, rows, handler, symbol] of [
      ['论文', state.papers, openPaper, 'paper'],
      ['会话', state.sessions, s => selectSession(s.id), 'chat']
    ]) {
      const items = rows.filter(r => r.title.toLowerCase().includes(query));
      if (!items.length) continue;
      results.append(el('h3', '', label + ' · ' + items.length));
      const group = el('div');
      const more = el('button', 'text-link', '显示更多' + label);
      group.append(more);
      function nextPage() {
        const offset = group.childElementCount - 1;
        for (const row of items.slice(offset, offset + 12)) {
          const button = el('button', '', row.title);
          button.prepend(icon(symbol));
          button.onclick = action(() => { finder.close(); return handler(row); });
          group.insertBefore(button, more);
        }
        if (offset) group.children[offset].focus();
        if (group.childElementCount > items.length) more.remove();
      }
      more.onclick = nextPage;
      nextPage();
      results.append(group);
    }
    if (query) {
      const text = input.value.trim();
      const link = el('button', 'find-notes', '在笔记中搜索“' + text + '”');
      link.prepend(icon('note'));
      link.onclick = action(() => { finder.close(); return searchNotes(text); });
      results.append(link);
    } else if (!results.children.length) results.append(el('p', 'empty', '输入关键词搜索笔记。'));
    results.scrollTop = 0;
  }
  function showFinder() {
    if (document.querySelector('dialog[open]') || $('workspace').inert) return;
    $('session-metrics').open = false;
    input.value = '';
    search();
    finder.showModal();
    input.focus();
  }
  $('search-all').querySelector('kbd').textContent = /Mac/.test(navigator.platform) ? '⌘ K' : 'Ctrl K';
  $('search-all').onclick = showFinder;
  input.oninput = search;
  $('close-finder').onclick = () => finder.close();
  finder.onkeydown = event => {
    const items = [input, ...$('matches').querySelectorAll('button')];
    if (event.key === 'Enter' && event.target === input && !event.isComposing) items[1]?.click();
    if (!['ArrowDown', 'ArrowUp'].includes(event.key) || event.isComposing) return;
    event.preventDefault();
    const i = items.indexOf(event.target) + (event.key === 'ArrowDown' ? 1 : -1);
    items[(i + items.length) % items.length].focus();
  };
  document.addEventListener('pointerdown', event => {
    if (!$('session-metrics').contains(event.target)) $('session-metrics').open = false;
  });
  document.addEventListener('keydown', event => {
    if (document.querySelector('dialog[open]') || event.isComposing) return;
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
      event.preventDefault();
      showFinder();
    }
    if (event.key !== 'Escape') return;
    if (!$('scrim').hidden) dismiss();
    else if ($('session-metrics').open) $('session-metrics').open = false;
    else if (!$('reader').hidden) $('close-reader').click();
  });
  return {dismiss};
}
