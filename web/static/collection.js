import {catalog} from './catalog.js';
import {$, el, action, download} from './ui.js';
import {state, searchable} from './state.js';
import {icon} from './icons.js';
import {createEditor, createFilters, chip} from './organization.js';

function indexLabel(paper) {
  if (paper.index_status === 'stale') return '原文已变化';
  if (paper.indexed) return '可检索';
  if (!paper.has_text) return '缺少正文';
  return paper.index_status === 'skipped' ? '无有效段落' : '待更新索引';
}

export function createCollection({openPaper, ask, refreshLibrary, saved}) {
  const revise = catalog(refreshLibrary);
  const selected = new Set();
  const selectAll = $('select-filtered'), submit = $('ask-papers');
  const filters = createFilters(render);
  const editor = createEditor(saved);
  let eligible = [], starting = false;

  const exportPapers = ids => download('/api/papers/bibtex', {paper_ids: ids}, 'PaperAgent-references.bib');
  $('export-papers').onclick = action(() => exportPapers([...selected]));

  function updateSelection() {
    const count = eligible.filter(p => selected.has(p.id)).length;
    selectAll.disabled = !eligible.length;
    selectAll.checked = !!count && count === eligible.length;
    selectAll.indeterminate = !!count && count < eligible.length;
    $('selection-bar').hidden = !selected.size;
    if (!selected.size) $('selection-detail').open = false;
    const lookup = new Map(state.papers.map(p => [p.id, p]));
    const missing = [...selected].some(id => !searchable(lookup.get(id)));
    $('selection-count').textContent = '已选 ' + selected.size + ' 篇' + (missing ? ' · 含失效文档' : '');
    $('selected-papers').replaceChildren(...[...selected].map(id => {
      const paper = lookup.get(id);
      const row = el('li');
      row.append(chip((searchable(paper) ? '' : '不可检索 · ') + (paper?.title || id), () => {
        selected.delete(id);
        render();
      }));
      return row;
    }));
    submit.disabled = starting || !selected.size || missing;
  }

  function card(paper) {
    const item = el('li', 'paper-card');
    const check = el('input', 'pick-paper');
    check.type = 'checkbox';
    check.disabled = !searchable(paper);
    check.checked = selected.has(paper.id);
    check.setAttribute('aria-label', '选择论文 ' + paper.title);
    if (check.disabled) check.title = '文档加入检索后可选择';
    check.onchange = () => {
      if (check.checked) selected.add(paper.id);
      else selected.delete(paper.id);
      updateSelection();
    };
    const content = el('div', 'paper-info');
    const title = el('h3');
    const label = el('label', '', paper.title);
    label.htmlFor = check.id = 'pick-' + paper.id;
    title.append(label);
    const metadata = el('div', 'paper-meta');
    const authors = Array.isArray(paper.authors) ? paper.authors.join('、') : paper.authors;
    metadata.append(el('span', searchable(paper) ? 'ready' : 'pending', indexLabel(paper)),
      el('span', '', [paper.format?.toUpperCase() || '原文未下载', authors, paper.venue, paper.published, paper.edition, paper.reading]
        .filter(Boolean).join(' · ')));
    content.append(title, metadata);
    if (paper.category || paper.tags?.length) {
      const labels = el('div', 'chips');
      if (paper.category) labels.append(el('span', 'category', paper.category));
      for (const tag of paper.tags || []) labels.append(el('span', 'tag', '#' + tag));
      content.append(labels);
    }
    const star = el('button', 'favorite-paper icon-button');
    star.title = paper.favorite ? '取消收藏' : '收藏';
    star.setAttribute('aria-label', star.title + ' ' + paper.title);
    star.setAttribute('aria-pressed', String(!!paper.favorite));
    star.append(icon('star'));
    star.onclick = action(async () => {
      star.disabled = true;
      try { await editor.patch(paper.id, {favorite: !paper.favorite}); }
      finally { star.disabled = false; }
    });
    const buttons = el('div', 'paper-actions');
    const edit = el('button', 'edit-paper', '整理');
    edit.title = '编辑分类和标签';
    edit.onclick = () => editor.edit(paper);
    const open = el('button', 'secondary open-paper', paper.has_original ? '阅读原文 ↗' : '查看来源 ↗');
    open.onclick = action(() => openPaper(paper));
    const bib = el('button', 'paper-bibtex', 'BibTeX');
    bib.title = '导出《' + paper.title + '》的 BibTeX';
    bib.onclick = action(() => exportPapers([paper.id]));
    const meta = el('button', 'edit-meta', '书目');
    meta.onclick = action(() => revise(paper.id));
    buttons.append(edit, meta, bib, open);
    item.append(check, content, star, buttons);
    return item;
  }

  function render() {
    const filtered = filters.filter(state.papers);
    eligible = filtered.filter(searchable);
    const total = state.papers.length;
    $('library-heading').textContent = (filtered.length === total ? total : filtered.length + ' / ' + total) + ' 篇';
    const list = $('paper-list');
    list.replaceChildren(...filtered.map(card));
    if (!filtered.length) list.append(el('li', 'empty', total
      ? '没有匹配的论文，试试调整筛选条件。' : '导入第一份文档，更新索引后即可提问。'));
    updateSelection();
  }
  function refresh() {
    filters.refresh();
    render();
  }
  function select(ids) {
    selected.clear();
    for (const id of ids) selected.add(id);
    render();
  }

  selectAll.onchange = () => {
    for (const p of eligible) {
      if (selectAll.checked) selected.add(p.id);
      else selected.delete(p.id);
    }
    render();
  };
  $('clear-selection').onclick = () => select([]);
  submit.onclick = action(async () => {
    if (submit.disabled) return;
    starting = submit.disabled = true;
    try {
      await ask([...selected]);
      select([]);
    } finally { starting = false; updateSelection(); }
  });
  return {refresh, select};
}
