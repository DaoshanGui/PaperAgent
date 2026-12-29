import {$, el, action, api} from './ui.js';
import {state} from './state.js';
import {icon} from './icons.js';
import {topicControls, labelNote} from './note-labels.js';
import {downloadNotes} from './notes.js';

import {searchPattern, highlight} from './highlight.js';

function noteContent(note, pattern) {
  const content = el('div', 'note-content');
  const fields = [
    ['', note.anchors.map(a => a.quote).join('\n\n')],
    ['回答结论', note.claim],
    ['我的批注', note.comment]
  ].filter(([, text]) => text);
  const toggle = el('button', 'text-link');
  function draw(expanded) {
    content.replaceChildren();
    let shortened = false;
    for (const [label, value] of fields) {
      const row = el(label ? 'p' : 'blockquote');
      if (label) row.append(el('strong', '', label));
      const text = el('span');
      let preview = value;
      if (!expanded) {
        preview = value.replace(/\s+/g, ' ');
        if (preview.length > 260) {
          const index = pattern ? preview.search(pattern) : 0;
          const start = Math.min(preview.length - 260, Math.max(0, index - 80));
          preview = (start ? '…' : '') + preview.slice(start, start + 260)
            + (start + 260 < preview.length ? '…' : '');
        }
        shortened ||= preview !== value;
      }
      highlight(text, preview, pattern);
      row.append(text);
      content.append(row);
    }
    if (expanded || shortened) {
      toggle.textContent = expanded ? '收起' : '展开全文';
      toggle.setAttribute('aria-expanded', String(expanded));
      toggle.onclick = () => draw(!expanded);
      content.append(toggle);
    }
  }
  draw(false);
  return content;
}

function fillMenu(select, options) {
  const previous = select.value, label = select.selectedOptions[0]?.textContent;
  select.replaceChildren(select.options[0], ...options.map(([id, text]) => new Option(text, id)));
  // Deleting the final note in a category must not silently widen an export.
  if (previous && !options.some(([value]) => value === previous)) select.add(new Option(label, previous));
  select.value = previous;
}

function updateMenus(papers) {
  const distinct = values => {
    const seen = new Map();
    for (const name of values) if (name) seen.set(name.toLowerCase(), name);
    return [...seen].sort((a, b) => a[1].localeCompare(b[1], 'zh'));
  };
  const sorted = [...papers].sort((a, b) => a.title.localeCompare(b.title, 'zh'));
  fillMenu($('notes-paper'), sorted.map(p => [p.id, p.title + ' (' + p.count + ')']));
  const categories = distinct(papers.map(p => p.category)).map(([id, name]) => ['+' + id, name]);
  fillMenu($('notes-category'), [['-', '未分类'], ...categories]);
  fillMenu($('notes-tag'), distinct(papers.flatMap(p => p.tags)));
}

export function createNoteCenter({setView, openPaper, actions}) {
  const view = $('notes-view'), list = $('center-notes'), search = $('note-search');
  const more = $('notes-more'), favorite = $('notes-favorite'), download = $('download-notes');
  const selectPage = $('notes-select-page'), selected = new Map();
  const sources = [...$('notes-source').querySelectorAll('button')];
  const pageSize = 20;
  let page = 1, result = null, request, timer, downloading = false;

  const topics = topicControls({selected, filter: change, refresh: () => load(true)});

  function filters() {
    const query = {sort: $('notes-sort').value};
    if (search.value.trim()) query.q = search.value.trim();
    if ($('notes-paper').value) query.paper_id = $('notes-paper').value;
    const source = sources.find(b => b.getAttribute('aria-pressed') === 'true').dataset.source;
    if (source !== 'all') query.source = source;
    if (topics.value !== null) query.topic = topics.value;
    const extra = {};
    if ($('notes-color').value) extra.color = $('notes-color').value;
    if ($('notes-category').value) extra.category = $('notes-category').value.slice(1);
    if ($('notes-tag').value) extra.tag = $('notes-tag').value;
    if ($('notes-comment').value) extra.annotated = $('notes-comment').value === 'yes';
    if (favorite.getAttribute('aria-pressed') === 'true') extra.favorite = true;
    const count = Object.keys(extra).length;
    more.querySelector('span').textContent = count ? '筛选 · ' + count : '筛选';
    more.classList.toggle('filtered', count > 0);
    $('notes-reset').hidden = Object.keys(query).length === 1 && !count;
    return {...query, ...extra};
  }

  function selection() {
    const ids = result?.items.map(n => n.id) || [];
    const count = ids.filter(id => selected.has(id)).length;
    selectPage.checked = !!count && count === ids.length;
    selectPage.indeterminate = count > 0 && count < ids.length;
    selectPage.disabled = !ids.length;
    $('move-topic').hidden = $('notes-clear').hidden = !selected.size;
    $('notes-clear').textContent = '清空已选 ' + selected.size + ' 条';
    download.disabled = downloading || !result?.total;
    download.querySelector('span').textContent = downloading ? '正在导出…'
      : selected.size ? '导出所选 ' + selected.size + ' 条'
      : !result?.total ? '导出笔记'
      : (result.filtered ? '导出结果 ' : '导出全部 ') + result.total + ' 条';
    for (const box of list.querySelectorAll('input')) box.checked = selected.has(box.value);
  }

  function card(note, paper, pattern) {
    const item = el('li', 'note-card'), head = el('header');
    item.dataset.noteId = note.id;
    const checkbox = el('input');
    checkbox.type = 'checkbox';
    checkbox.value = note.id;
    checkbox.setAttribute('aria-label', '选择笔记 ' + paper.title);
    checkbox.onchange = () => {
      if (checkbox.checked) selected.set(note.id, note.topic);
      else selected.delete(note.id);
      selection();
    };
    const title = el('h3');
    title.title = paper.title;
    highlight(title, paper.title, pattern);
    const cited = note.source === 'citation';
    const badge = el('span', cited ? 'note-type cited' : 'note-type', cited ? '回答引用' : '原文划线');
    head.append(checkbox, title, labelNote(item, note), badge);
    const pages = [...new Set(note.anchors.map(a => a.page))];
    const foot = el('footer');
    const locate = el('button', 'text-link locate-note');
    locate.disabled = !pages.length || !paper.has_original;
    const label = !paper.has_original ? '原文不可用' : !pages.length ? '无原文位置'
      : '第 ' + pages.slice(0, 3).join('、') + ' 页' + (pages.length > 3 ? ' 等' : '') + ' · 查看原文';
    locate.append(icon('locate'), label);
    locate.onclick = action(() => openPaper(paper, {noteId: note.id}));
    const edit = el('button', 'edit-note', '编辑');
    edit.onclick = () => actions.edit(paper, note, note);
    const remove = el('button', 'remove-note', '删除');
    remove.onclick = action(() => actions.remove(paper, note));
    foot.append(locate, edit, remove);
    item.append(head, noteContent(note, pattern), foot);
    return item;
  }

  function empty(heading, hint, label, click) {
    const button = el('button', 'secondary', label);
    button.onclick = action(click);
    $('notes-empty').replaceChildren(icon('bookmark'), el('strong', '', heading), el('span', '', hint), button);
    $('notes-empty').hidden = false;
  }

  function render(data, query) {
    result = {...data, query, filtered: Object.keys(query).length > 1};
    if (!data.total) selected.clear();
    page = data.page;
    const papers = new Map(data.papers.map(p => [p.id, p]));
    const all = data.papers.reduce((sum, p) => sum + p.count, 0);
    $('notes-overview').textContent = all ? all + ' 条笔记 · 来自 ' + papers.size + ' 篇论文'
      : '集中查看划线摘录、回答引用和个人批注。';
    $('notes-count').textContent = '共 ' + data.total + ' 条';
    updateMenus(data.papers);
    const pattern = searchPattern(query.q || '');
    list.replaceChildren(...data.items.map(n => card(n, papers.get(n.paper_id), pattern)));
    $('notes-empty').hidden = true;
    if (!all) empty('还没有笔记', '阅读时选中文字划线批注，或在回答的引用旁点击“存笔记”。',
      '打开论文库', () => $('show-library').click());
    else if (!data.total) empty('没有匹配的笔记', '尝试其他关键词，或清除筛选条件。', '重置筛选', () => reset());
    $('notes-page').textContent = page + ' / ' + data.pages;
    $('notes-pages').hidden = data.pages < 2;
    $('notes-back').disabled = page === 1;
    $('notes-next').disabled = page === data.pages;
    selection();
  }

  async function load(scroll = false) {
    clearTimeout(timer);
    request?.abort();
    const controller = new AbortController();
    request = controller;
    const query = filters();
    result = null;
    selection();
    list.inert = $('notes-pages').inert = true;
    list.setAttribute('aria-busy', 'true');
    try {
      const params = new URLSearchParams({...query, page, page_size: pageSize});
      const [data] = await Promise.all([
        api('/api/notes?' + params, {signal: controller.signal}), topics.update()
      ]);
      if (controller.signal.aborted) return;
      render(data, query);
      if (scroll) view.scrollTop = 0;
    } catch (error) {
      if (controller.signal.aborted) return;
      list.replaceChildren();
      $('notes-pages').hidden = true;
      $('notes-count').textContent = '';
      empty('暂时无法读取笔记', error.message, '重试', () => load());
    } finally {
      if (!controller.signal.aborted) {
        list.inert = $('notes-pages').inert = false;
        list.removeAttribute('aria-busy');
      }
    }
  }

  function change(delayed = false, targetPage = 1) {
    selected.clear();
    page = targetPage;
    if (!delayed) return load(true);
    clearTimeout(timer);
    request?.abort();
    result = null;
    selection();
    list.inert = $('notes-pages').inert = true;
    timer = setTimeout(() => load(true), 170);
  }
  function reset(text = '', targetPage = 1) {
    search.value = text;
    topics.reset();
    for (const select of view.querySelectorAll('select:not(#notes-format)')) select.selectedIndex = 0;
    for (const button of sources) button.setAttribute('aria-pressed', String(button.dataset.source === 'all'));
    favorite.setAttribute('aria-pressed', 'false');
    return change(false, targetPage);
  }
  async function open(text, note) {
    if (!$('reader').hidden) $('close-reader').click();
    setView('notes');
    if (text === undefined) return load();
    await reset(text, note ? Math.floor(note.position / pageSize) + 1 : 1);
    if (note) {
      const item = [...list.children].find(node => node.dataset.noteId === note.note_id);
      if (item) {
        item.tabIndex = -1;
        item.focus({preventScroll: true});
        item.scrollIntoView({block: 'center'});
      }
    }
  }
  function changed({removedId, saved} = {}) {
    if (removedId) selected.delete(removedId);
    if (saved && selected.has(saved.id)) selected.set(saved.id, saved.topic);
    if (state.activeView === 'notes') return load();
  }
  $('show-notes').onclick = () => open();
  $('all-notes').onclick = () => open('');
  $('notes-reset').onclick = () => reset();
  search.oninput = () => change(true);
  search.onkeydown = event => {
    if (event.key === 'Enter' && !event.isComposing) change();
  };
  $('notes-sort').onchange = () => { page = 1; load(true); };
  for (const id of ['notes-paper', 'notes-category', 'notes-tag', 'notes-comment', 'notes-color']) {
    $(id).onchange = () => change();
  }
  more.onclick = () => {
    const panel = $('notes-filters');
    panel.hidden = !panel.hidden;
    more.setAttribute('aria-expanded', String(!panel.hidden));
  };
  favorite.onclick = () => {
    favorite.setAttribute('aria-pressed', String(favorite.getAttribute('aria-pressed') !== 'true'));
    change();
  };
  for (const button of sources) button.onclick = () => {
    for (const option of sources) option.setAttribute('aria-pressed', String(option === button));
    change();
  };
  selectPage.onchange = () => {
    if (!result) return;
    for (const note of result.items) {
      if (selectPage.checked) selected.set(note.id, note.topic);
      else selected.delete(note.id);
    }
    selection();
  };
  $('notes-clear').onclick = () => { selected.clear(); selection(); };
  $('notes-back').onclick = () => { page--; load(true); };
  $('notes-next').onclick = () => { page++; load(true); };
  download.onclick = action(async () => {
    if (!result?.total || downloading) return;
    downloading = true;
    selection();
    try {
      await downloadNotes(result.query, $('notes-format').value, selected.size || result.total,
        selected.size ? [...selected.keys()] : undefined);
    } catch (error) {
      if (error.status === 409) { selected.clear(); await load(); }
      throw error;
    } finally { downloading = false; selection(); }
  });
  window.addEventListener('focus', () => {
    if (state.activeView === 'notes' && !$('note-dialog').open) load();
  });
  return {open, changed};
}
