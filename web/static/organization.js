import {$, el, api, notify} from './ui.js';
import {state} from './state.js';
import {icon} from './icons.js';

const key = value => value.trim().toLocaleLowerCase();

// Keep the original spelling when the same label occurs on several papers.
function distinct(values) {
  const options = new Map();
  for (const value of values) {
    if (value && !options.has(key(value))) options.set(key(value), value);
  }
  return options;
}

function vocabulary() {
  const sort = values => [...distinct(values).values()].sort((a, b) => a.localeCompare(b, 'zh'));
  return {
    categories: sort(state.papers.map(p => p.category)),
    tags: sort(state.papers.flatMap(p => p.tags || [])),
  };
}

export function chip(name, remove) {
  const button = el('button', 'chip', name);
  button.type = 'button';
  button.append(icon('close'));
  button.setAttribute('aria-label', '移除' + name);
  button.onclick = remove;
  return button;
}

export function createFilters(render) {
  const search = $('paper-search'), category = $('filter-category'), tag = $('filter-tag');
  const status = $('filter-status'), favorite = $('filter-favorite');
  const tags = new Map();
  const onlyFavorites = () => favorite.getAttribute('aria-pressed') === 'true';

  function refresh() {
    const {categories, tags: available} = vocabulary();
    const current = category.value;
    category.replaceChildren(new Option('全部分类', ''), new Option('未分类', '-'),
      ...categories.map(name => new Option(name, '+' + key(name))));
    if ([...category.options].some(o => o.value === current)) category.value = current;
    tag.replaceChildren(new Option(tags.size ? '添加标签筛选' : '全部标签', ''),
      ...available.filter(name => !tags.has(key(name))).map(name => new Option(name, name)));
    $('active-tags').replaceChildren(...[...tags].map(([id, name]) => chip(name, () => {
      tags.delete(id);
      refresh();
      render();
    })));
  }
  function filter(papers) {
    const terms = key(search.value).split(/\s+/).filter(Boolean);
    const filtered = !!(terms.length || category.value || status.value || onlyFavorites() || tags.size);
    $('reset-filters').hidden = !filtered;
    return papers.filter(paper => {
      if (onlyFavorites() && !paper.favorite) return false;
      const group = paper.category ? '+' + key(paper.category) : '-';
      if (category.value && group !== category.value) return false;
      const index = paper.index_status || (paper.indexed ? 'ready' : 'pending');
      if (status.value && status.value !== (index === 'stale' ? 'pending' : index)) return false;
      const labels = (paper.tags || []).map(key);
      for (const label of tags.keys()) if (!labels.includes(label)) return false;
      const text = key([paper.title, paper.authors, paper.venue, paper.category, ...labels].join(' '));
      return terms.every(term => text.includes(term));
    });
  }

  search.oninput = category.onchange = status.onchange = render;
  favorite.onclick = () => {
    favorite.setAttribute('aria-pressed', String(!onlyFavorites()));
    render();
  };
  tag.onchange = () => {
    if (tag.value) tags.set(key(tag.value), tag.value);
    refresh();
    render();
  };
  $('reset-filters').onclick = () => {
    tags.clear();
    search.value = category.value = status.value = '';
    favorite.setAttribute('aria-pressed', 'false');
    refresh();
    render();
  };
  return {refresh, filter};
}

export function createEditor(saved) {
  const dialog = $('paper-editor'), category = $('edit-category'), input = $('edit-tags');
  const error = $('editor-error'), submit = $('save-editor');
  let paper, tags, choices;

  async function patch(id, changes) {
    const data = await api('/api/papers/' + encodeURIComponent(id) + '/organization', {
      method: 'PATCH', body: JSON.stringify(changes)
    });
    saved(data);
    notify();
  }

  function draw() {
    $('tag-editor').replaceChildren(...[...tags].map(([id, name]) => chip(name, () => {
      tags.delete(id);
      draw();
      input.focus();
    })));
    const suggestions = choices.filter(name => !tags.has(key(name)) && key(name).includes(key(input.value)));
    $('tag-options').replaceChildren(...suggestions.slice(0, 8).map(name => {
      const button = el('button', 'chip', '＋ ' + name);
      button.type = 'button';
      button.onclick = () => { input.value = name; add(); input.focus(); };
      return button;
    }));
  }

  function add() {
    const names = input.value.split(/[,，、\n]/).map(s => s.trim()).filter(Boolean);
    const next = distinct([...tags.values(), ...names]);
    if (next.size > 20 || names.some(name => [...name].length > 32)) {
      error.textContent = '最多可添加 20 个标签，每个标签不超过 32 字。';
      input.focus();
      return false;
    }
    tags = next;
    input.value = error.textContent = '';
    draw();
    return true;
  }

  function edit(item) {
    paper = item;
    $('editor-paper').textContent = item.title;
    category.value = item.category || '';
    input.value = error.textContent = '';
    tags = distinct(item.tags || []);
    const options = vocabulary();
    choices = options.tags;
    $('category-options').replaceChildren(...options.categories.map(name => new Option(name, name)));
    draw();
    dialog.showModal();
    category.focus();
  }
  $('close-editor').onclick = $('cancel-editor').onclick = () => dialog.close();
  dialog.oncancel = event => { if (submit.disabled) event.preventDefault(); };
  input.oninput = draw;
  input.onkeydown = event => {
    if (!event.isComposing && ['Enter', ',', '，', '、'].includes(event.key)) {
      event.preventDefault();
      add();
    }
  };
  $('organization-form').onsubmit = async event => {
    event.preventDefault();
    if (submit.disabled || !add()) return;
    const changes = {};
    if (category.value.trim() !== (paper.category || '')) changes.category = category.value.trim();
    const labels = [...tags.values()];
    if (JSON.stringify(labels) !== JSON.stringify(paper.tags || [])) changes.tags = labels;
    if (!Object.keys(changes).length) return dialog.close();
    submit.disabled = $('cancel-editor').disabled = $('close-editor').disabled = true;
    try {
      await patch(paper.id, changes);
      dialog.close();
    } catch (err) { error.textContent = err.message; }
    finally { submit.disabled = $('cancel-editor').disabled = $('close-editor').disabled = false; }
  };
  return {edit, patch};
}
