import {$} from './ui.js';
import {read, write} from './state.js';
import {createFinder} from './finder.js';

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

  const showFinder = createFinder({selectSession, openPaper, searchNotes});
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
