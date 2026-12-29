// Offsets refer to Unicode code points on a page of the original document.
import {$, el, action, api, request} from './ui.js';
import {labelNote, setupColors, loadTopics} from './note-labels.js';

const length = text => Array.from(text).length;
export const endOf = anchor => anchor.start + length(anchor.quote);

export function selectionAnchors(range, pages, offsets) {
  const boundary = (node, offset) => {
    if (!offsets.has(node)) return null;
    const page = Number(node.parentElement.closest('.source-page').dataset.page);
    return {page, position: offsets.get(node) + length(node.data.slice(0, offset))};
  };
  const first = boundary(range.startContainer, range.startOffset);
  const last = boundary(range.endContainer, range.endOffset);
  if (!first || !last) return [];
  const anchors = [];
  for (const page of pages) {
    if (page.page < first.page || page.page > last.page) continue;
    const start = page.page === first.page ? first.position : 0;
    const end = page.page === last.page ? last.position : undefined;
    const quote = Array.from(page.text).slice(start, end).join('');
    if (quote.trim()) anchors.push({page: page.page, start, quote});
  }
  return anchors;
}

const path = (paper, note) => '/api/papers/' + encodeURIComponent(paper.id) + '/notes'
  + (note ? '/' + encodeURIComponent(note.id) : '');
const fields = note => ({
  claim: note.claim, comment: note.comment, topic: note.topic || '', color: note.color || 'green'
});

export async function downloadNotes(filters, format, expectedCount, ids, title = 'PaperAgent') {
  const response = await request('/api/notes/export', {
    method: 'POST', body: JSON.stringify({filters, format, expected_count: expectedCount, note_ids: ids})
  });
  const url = URL.createObjectURL(await response.blob());
  const link = el('a');
  link.href = url;
  link.download = title + '-笔记.' + (format === 'json' ? 'json' : 'md');
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// One dialog and one save path for the reader and the workspace notebook.
export function createNoteActions(changed) {
  const dialog = $('note-dialog'), save = $('save-note');
  setupColors();
  let draft = null;
  function edit(paper, {anchors, claim = '', comment = ''}, existing = null, citation = null) {
    if (!anchors.length && !existing) return;
    draft = {anchors, existing, citation, paper};
    $('note-paper').textContent = paper.title;
    $('note-quote').textContent = anchors.map(a => a.quote).join('\n');
    $('note-claim').value = claim;
    $('claim-label').hidden = !claim;
    $('note-comment').value = comment;
    $('note-topic').value = existing?.topic || '';
    $('note-form').elements.namedItem('color').value = existing?.color || 'green';
    // Suggestions are optional. A failed lookup must not prevent saving a note.
    loadTopics().catch(() => {});
    $('note-error').textContent = '';
    dialog.showModal();
    $('note-comment').focus();
  }
  async function remove(paper, note) {
    if (!confirm('删除这条论文笔记？')) return;
    try {
      await api(path(paper, note), {method: 'DELETE', body: JSON.stringify(fields(note))});
    } catch (error) {
      if (error.status === 409 || error.status === 404) await changed(paper);
      throw error;
    }
    await changed(paper, {removedId: note.id});
  }
  $('cancel-note').onclick = () => dialog.close();
  dialog.onclose = action(async () => {
    const stale = draft?.stale;
    draft = null;
    if (stale) await changed(stale);
  });
  dialog.oncancel = event => { if (save.disabled) event.preventDefault(); };
  $('note-form').onsubmit = action(async event => {
    event.preventDefault();
    if (save.disabled || !draft) return;
    const {anchors, existing, citation, paper} = draft;
    const body = {
      claim: $('note-claim').value, comment: $('note-comment').value,
      topic: $('note-topic').value, color: $('note-form').elements.namedItem('color').value
    };
    if (existing) body.expected = fields(existing);
    else body.anchors = anchors;
    if (citation) body.citation = citation;
    save.disabled = $('cancel-note').disabled = true;
    let saved;
    try {
      saved = await api(path(paper, existing), {
        method: existing ? 'PATCH' : 'POST', body: JSON.stringify(body)
      });
    } catch (error) {
      // Preserve the user's unsaved text until they close the dialog.
      if (existing && (error.status === 409 || error.status === 404)) draft.stale = paper;
      $('note-error').textContent = error.message;
      return;
    } finally { save.disabled = $('cancel-note').disabled = false; }
    dialog.close();
    await changed(paper, {saved});
  });
  return {edit, remove};
}

export function notebook({refresh, actions}) {
  let paper = null, notes = [];
  const buttons = (text, handler) => {
    const button = el('button', 'secondary', text);
    button.onclick = action(handler);
    return button;
  };
  function showList(visible) {
    $('notes-panel').hidden = !visible;
    $('toggle-notes').setAttribute('aria-expanded', String(visible));
  }
  function reset(next) {
    if (next?.id !== paper?.id) showList(false);
    paper = next;
    notes = [];
    $('note-list').replaceChildren();
    $('toggle-notes').disabled = !next?.has_original;
    $('toggle-notes').textContent = '本篇笔记';
    $('export-notes').disabled = true;
  }
  function display(items, activeId) {
    notes = items;
    $('toggle-notes').textContent = '本篇笔记 · ' + items.length;
    $('export-notes').disabled = !items.length;
    $('note-list').replaceChildren(...items.map(note => {
      const item = el('li');
      if (note.id === activeId) item.className = 'active-note';
      item.append(labelNote(item, note));
      item.append(el('blockquote', '', note.anchors.map(a => a.quote).join('\n')));
      if (note.claim) item.append(el('p', '', '回答结论：' + note.claim));
      if (note.comment) item.append(el('p', '', '我的批注：' + note.comment));
      if (note.stale) item.append(el('small', '', '原文版本已变化，保留原摘录。'));
      else if (note.anchors.length) item.append(buttons('定位 · 第 ' + note.anchors[0].page + ' 页', () => {
        showList(false);
        return refresh(paper, note.anchors);
      }));
      item.append(buttons('编辑', () => actions.edit(paper, note, note)),
        buttons('删除', () => actions.remove(paper, note)));
      return item;
    }));
    if (activeId) {
      showList(true);
      $('note-list').querySelector('.active-note')?.scrollIntoView({block: 'nearest'});
    }
    if (!items.length) $('note-list').append(el('li', '', '还没有笔记。选中原文后点击“划线批注”。'));
  }
  function edit(anchors, claim = '', citation = null) {
    actions.edit(paper, {anchors, claim}, null, citation);
  }
  function changed(owner) {
    if ($('reader').hidden || paper?.id !== owner.id) return;
    showList(true);
    return refresh(paper);
  }
  $('toggle-notes').onclick = () => showList($('notes-panel').hidden);
  $('export-notes').onclick = action(() =>
    downloadNotes({paper_id: paper.id}, 'markdown', notes.length, notes.map(n => n.id), paper.title));
  return {reset, display, edit, changed};
}
