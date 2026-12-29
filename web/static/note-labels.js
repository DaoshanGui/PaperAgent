import {$, el, api, action} from './ui.js';

const colors = {green: '绿色', yellow: '黄色', blue: '蓝色', pink: '粉色', purple: '紫色'};

export function labelNote(item, note) {
  item.dataset.color = note.color || 'green';
  const label = el('span', 'note-label', note.topic || '未归类');
  const dot = el('span', 'note-swatch');
  const name = colors[item.dataset.color];
  dot.title = name;
  dot.setAttribute('role', 'img');
  dot.setAttribute('aria-label', name + '批注');
  label.prepend(dot);
  return label;
}

export function setupColors() {
  for (const [value, name] of Object.entries(colors)) {
    const label = el('label');
    label.dataset.color = value;
    const input = el('input');
    input.type = 'radio';
    input.name = 'color';
    input.value = value;
    label.append(input, name);
    $('note-palette').append(label);
    $('notes-color').add(new Option(name, value));
  }
}

export async function loadTopics() {
  const rows = await api('/api/notes/topics');
  $('known-topics').replaceChildren(...rows.filter(row => row.name).map(row => new Option(row.name, row.name)));
  return rows;
}

export function topicControls({selected, filter, refresh}) {
  const strip = $('topic-strip'), dialog = $('topic-dialog'), save = $('save-topic');
  let value = null;
  function display(rows) {
    strip.replaceChildren();
    const options = [{name: null}, ...rows];
    // Preserve the active restriction when its last note is moved in another tab.
    if (!options.some(r => r.name === value)) options.push({name: value, count: 0});
    strip.hidden = options.length === 1;
    for (const {name, count} of options) {
      const button = el('button', '', name === null ? '全部主题' : name || '未归类');
      if (count !== undefined) button.append(el('small', '', count));
      button.setAttribute('aria-pressed', String(name === value));
      button.onclick = () => {
        if (value === name) return;
        value = name;
        display(rows);
        filter();
      };
      strip.append(button);
    }
    const active = strip.querySelector('[aria-pressed=true]');
    if (active && strip.scrollWidth > strip.clientWidth) {
      const left = active.getBoundingClientRect().left - strip.getBoundingClientRect().left;
      if (left < 0 || left + active.offsetWidth > strip.clientWidth) strip.scrollLeft += left;
    }
  }
  let revision = 0;
  async function update() {
    const request = ++revision;
    const rows = await loadTopics();
    if (request === revision) display(rows);
  }
  let previous;
  $('move-topic').onclick = () => {
    if (!$('reader').hidden) $('close-reader').click();
    previous = Object.fromEntries(selected);
    $('topic-count').textContent = '修改已选的 ' + selected.size + ' 条笔记，原有划线颜色和批注会保留。';
    $('batch-topic').value = '';
    $('topic-error').textContent = '';
    dialog.showModal();
    $('batch-topic').focus();
  };
  $('cancel-topic').onclick = () => dialog.close();
  dialog.oncancel = event => { if (save.disabled) event.preventDefault(); };
  $('topic-form').onsubmit = action(async event => {
    event.preventDefault();
    if (save.disabled) return;
    save.disabled = $('cancel-topic').disabled = true;
    const topic = $('batch-topic').value.trim();
    try {
      await api('/api/notes/topic', {method: 'POST', body: JSON.stringify({previous, topic})});
    } catch (error) {
      $('topic-error').textContent = error.message;
      if (error.status === 409) {
        selected.clear();
        await refresh();
      }
      return;
    } finally { save.disabled = $('cancel-topic').disabled = false; }
    dialog.close();
    selected.clear();
    await refresh();
  });
  return {update, get value() { return value; }, reset() { value = null; }};
}
