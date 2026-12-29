import {$, action, api} from './ui.js';

export function createReaderFind({open, jump}) {
  const form = $('reader-search'), button = $('find-paper'), input = $('reader-keyword');
  const back = $('previous-hit'), next = $('next-hit'), count = $('reader-count');
  let index, items, more, request;

  function show(visible) {
    form.hidden = !visible;
    button.setAttribute('aria-expanded', String(visible));
  }
  function reset(paper, text) {
    button.disabled = !paper.has_original;
    show(!!text && !!paper.has_original);
    input.value = text;
    count.value = '';
    back.disabled = next.disabled = true;
    items = [];
    index = 0;
    request = null;
  }
  async function find(url, query, version, signal) {
    request = signal;
    $('reader-hint').textContent = '正在查找原文…';
    const data = await api(url + '/reader/find', {
      method: 'POST', signal, body: JSON.stringify({q: query, version})
    }).catch(error => { if (!signal.aborted) throw error; });
    if (signal.aborted) return [];
    items = data.locations.map((item, hit) => ({...item, hit}));
    more = data.more;
    back.disabled = next.disabled = items.length < 2;
    $('reader-hint').textContent = !items.length ? '当前原文没有匹配内容。'
      : data.first_term ? '关键词分散在不同位置，已定位第一个关键词。'
      : more ? '仅显示前 200 处匹配。' : '';
    update();
    return items;
  }
  function update() {
    count.value = items.length ? (index + 1) + ' / ' + items.length + (more ? '+' : '') : '0 / 0';
  }
  function focus() {
    if (!items.length || request?.aborted) return;
    const content = $('reader-content');
    content.querySelectorAll('.current-hit').forEach(node => node.classList.remove('current-hit'));
    const active = content.querySelectorAll('[data-hit="' + index + '"]');
    active.forEach(node => node.classList.add('current-hit'));
    active[0]?.scrollIntoView({block: 'center', behavior: 'instant'});
  }
  async function move(step) {
    if (!items.length || request?.aborted) return;
    index = (index + step + items.length) % items.length;
    update();
    const previous = request;
    await jump(items[index].page);
    if (previous === request) focus();
  }
  function toggle() {
    show(form.hidden);
    if (!form.hidden) { input.focus(); input.select(); }
    else button.focus();
  }
  button.onclick = $('close-find').onclick = toggle;
  back.onclick = action(() => move(-1));
  next.onclick = action(() => move(1));
  form.onsubmit = action(event => {
    event.preventDefault();
    const text = input.value.trim();
    if (text) return open(text);
  });
  form.onkeydown = event => {
    if (event.key === 'Escape') {
      event.preventDefault();
      event.stopPropagation();
      toggle();
    }
  };
  return {reset, find, focus};
}
