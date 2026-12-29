import {readerDesk} from './reader-desk.js';
import {notebook, selectionAnchors, endOf} from './notes.js';
import {readingHints} from './profile.js';
import {createReaderFind} from './reader-find.js';
import {pdfViewport} from './viewport.js';
import {rememberRead} from './home.js';
import {state, paperScope} from './state.js';
import {$, el, api, action, notify} from './ui.js';

export function createReader({setView, insert, changed: layoutChanged, closed, noteActions}) {
  let readerPaper = null;
  let selectedPassage = '';
  let readerRequest = 0;
  let readerPages = [], selectedAnchors = [];
  let textOffsets = new WeakMap();
  const locationOf = a => ({page: a.page, start: a.start, end: endOf(a), quote: a.quote});
  const notes = notebook({actions: noteActions, refresh: (paper, anchors = []) =>
    openPaper(paper, {deferHints: true, locations: anchors.map(locationOf)})});
  const hints = readingHints({el, api, locate: action((paper, link) =>
    openPaper(paper, {locations: [locationOf(link)]}))});
  let viewport, requests, returnFocus, versionRead;
  const finder = createReaderFind({
    open: findText => openPaper(readerPaper, {findText, deferHints: true}),
    jump: page => viewport?.jump(page)
  });
  const desk = readerDesk({openPaper, expand, current: () => viewport?.current() || 1});
  function savePosition() {
    if (versionRead) rememberRead(readerPaper.id, versionRead, viewport?.current() || 1);
  }
  window.addEventListener('pagehide', savePosition);
  function release() {
    savePosition();
    desk.release();
    versionRead = null;
    viewport?.close();
    viewport = null;
    requests?.abort();
    hints.close();
    $('start-hints').hidden = true;
    readerPages = [];
    selectedAnchors = [];
    textOffsets = new WeakMap();
  }
  async function openReference(ref, instance = null, jobId = null, {deferHints = true} = {}) {
    const paper = state.papers.find(p => p.id === ref.paper_id) || ref;
    const owner = {...paper, id: ref.paper_id};
    const source = jobId ? {job_id: jobId, citation_id: instance.id} : null;
    await openPaper(owner, {locations: instance?.locations || [], instance, source, deferHints});
  }
  function externalLink(href, text) {
    const link = el('a', '', text);
    link.href = href;
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    return link;
  }
  async function openPaper(paper, {locations = [], instance, source, resume, noteId, findText = '', deferHints = true} = {}) {
    if ($('reader').hidden) returnFocus = document.activeElement;
    const request = ++readerRequest;
    release();
    requests = new AbortController();
    const signal = requests.signal;
    readerPaper = paper;
    notes.reset(paper);
    finder.reset(paper, findText);
    if (findText && !$('notes-panel').hidden) $('toggle-notes').click();
    $('annotate').disabled = true;
    selectedPassage = '';
    $('ask-selection').disabled = true;
    $('reader-title').textContent = paper.title;
    $('reader-content').replaceChildren();
    $('reader-footer').replaceChildren();
    $('reader').hidden = false;
    document.body.classList.add('reading');
    layoutChanged();
    if ($('workspace').inert) $('close-reader').focus();
    $('reader-hint').textContent = locations.length ? '已高亮引用依据，点击页码定位。' : '选中原文可以提问或添加笔记。';
    if (paper.source) $('reader-footer').append(externalLink(paper.source, '论文来源 ↗'));
    if (!paper.has_original) {
      $('reader-content').append(el('p', '', '当前没有保存原始文件，请通过来源链接访问。'));
      return;
    }
    const url = `/api/papers/${encodeURIComponent(paper.id)}`;
    $('reader-footer').append(externalLink(url + '/original', '原始文件 ↗'));
    const fetchPart = path => api(path, {signal});
    const response = await Promise.all([fetchPart(url + '/reader/manifest'), fetchPart(url + '/notes'), fetchPart('/api/profile')])
      .catch(error => { if (!signal.aborted) throw error; });
    if (signal.aborted || request !== readerRequest) return;
    const [documentData, items, profile] = response;
    const version = '?version=' + encodeURIComponent(documentData.document_version);
    const isPdf = !!documentData.pages[0]?.width;
    const load = (number, abort = signal) => api(url + '/reader/pages/' + number + version, {signal: abort});
    for (const note of items) {
      note.stale = (note.document_version && note.document_version !== documentData.document_version)
        || note.anchors.some(a => a.page > documentData.page_count);
    }
    notes.display(items, noteId);
    if (noteId) {
      const note = items.find(n => n.id === noteId);
      if (note && !note.stale) {
        locations = note.anchors.map(locationOf);
        $('reader-hint').textContent = '已高亮这条笔记的原文。';
      } else {
        $('reader-hint').textContent = note ? '原文版本已变化，已保留笔记。' : '未找到这条笔记。';
      }
    }
    if (findText) {
      locations = await finder.find(url, findText, documentData.document_version, signal);
      if (signal.aborted) return;
    }
    // Where annotations overlap, the selected note takes priority, then the newest one.
    const saved = items.filter(note => !note.stale)
      .sort((a, b) => Number(b.id === noteId) - Number(a.id === noteId))
      .flatMap(note => note.anchors.map(anchor => ({...locationOf(anchor), color: note.color || 'green'})));
    const changed = instance?.document_version && instance.document_version !== documentData.document_version;
    if (changed) {
      locations = [];
      source = null;
      $('reader-hint').textContent = '原文版本已变化，仅展示当前论文。';
    } else if (instance?.precision === 'paper') {
      $('reader-hint').textContent = '这条引用仅定位到论文，未保留可核验的段落位置。';
    }
    function render(page) {
      const section = el('section', 'source-page');
      section.dataset.page = page.page;
      section.id = `source-page-${page.page}`;
      section.append(el('h3', '', isPdf ? `第 ${page.page} 页` : '原文'));
      // Older manual highlights have no document digest. Verify the actual
      // Unicode slice before marking a position that may now contain new text.
      const targets = locations.filter(l => l.page === page.page);
      const savedHere = saved.filter(a => a.page === page.page);
      const chars = isPdf && !savedHere.length && !targets.length ? [] : Array.from(page.text);
      const matches = a => !a.quote || chars.slice(a.start, a.end).join('') === a.quote;
      const ranges = targets.filter(matches).sort((a,b) => a.start - b.start);
      if (targets.length !== ranges.length) $('reader-hint').textContent = '原文已变化，未高亮不匹配的摘录。';
      const noted = savedHere.filter(matches);
      const at = (items, offset) => items.find(r => r.start <= offset && offset < r.end);
      function segment(offset, className, value) {
        const match = at(ranges, offset);
        const node = el(match ? 'mark' : 'span', className, value);
        if (match?.hit !== undefined) node.dataset.hit = match.hit;
        const note = at(noted, offset);
        if (note) {
          node.classList.add('annotated');
          node.dataset.color = note.color;
        }
        return node;
      }
      if (isPdf) {
        const sheet = el('div', 'pdf-sheet');
        sheet.style.aspectRatio = `${page.width} / ${page.height}`;
        const image = el('img');
        image.src = `${url}/pages/${page.page}.png${version}`;
        image.onerror = () => { if (image.isConnected) notify('页面图片加载失败，请重新打开文档。'); };
        image.alt = ''; image.loading = 'lazy'; image.draggable = false;
        const layer = el('div', 'pdf-text-layer');
        layer.setAttribute('aria-label', `第 ${page.page} 页文字`);
        let lastWindow = -1;
        for (const char of page.characters) {
          if (!char.box) {
            const node = document.createTextNode(char.text);
            textOffsets.set(node, char.offset); layer.append(node); continue;
          }
          const [x0,y0,x1,y1] = char.box;
          const span = segment(char.offset, 'pdf-char', char.text);
          const windowStart = char.offset - char.offset % profile.window_chars;
          if (windowStart !== lastWindow) { span.dataset.windowStart = windowStart; lastWindow = windowStart; }
          textOffsets.set(span.firstChild, char.offset);
          Object.assign(span.style, {left: `${x0 / page.width * 100}%`, top: `${y0 / page.height * 100}%`,
            width: `${(x1-x0) / page.width * 100}%`, height: `${(y1-y0) / page.height * 100}%`,
            fontSize: `${(y1-y0) / page.width * 100}cqw`});
          layer.append(span);
        }
        sheet.append(image, layer);
        section.append(sheet);
      } else {
        const text = el('pre', 'source-text');
        const windows = Array.from({length: Math.ceil(chars.length / profile.window_chars)}, (_, i) => i * profile.window_chars);
        const stops = [...new Set([...windows, chars.length, ...[...ranges, ...noted].flatMap(r => [r.start, r.end])])].sort((a,b) => a-b);
        for (let i = 1; i < stops.length; i++) {
          const start = stops[i-1];
          const node = document.createTextNode(chars.slice(start, stops[i]).join(''));
          textOffsets.set(node, start);
          const part = segment(start);
          if (start % profile.window_chars === 0) part.dataset.windowStart = start;
          part.append(node); text.append(part);
        }
        section.append(text);
      }
      hints.schedule();
      return section;
    }
    const content = $('reader-content');
    content.scrollTop = 0;
    const targets = [...new Set(locations.map(l => l.page))];
    if (resume && resume.version !== documentData.document_version) {
      $('reader-hint').textContent = '原文版本已变化，已从首页打开。';
    } else if (resume && resume.page <= documentData.page_count) {
      targets.push(resume.page);
    }
    if (isPdf) {
      viewport = pdfViewport(content, documentData.pages, load, render);
      await viewport.jump(targets[0] || 1);
    } else {
      const text = await load(1).catch(error => { if (!signal.aborted) throw error; });
      if (signal.aborted) return;
      readerPages = [text];
      content.append(render(text));
      content.querySelector('mark')?.scrollIntoView({block: 'center'});
    }
    if (signal.aborted) return;
    versionRead = documentData.document_version;
    desk.attach(paper, documentData, viewport, signal);
    savePosition();
    if (findText) finder.focus();
    for (const page of findText ? [] : targets) {
      const button = el('button', 'secondary', `第 ${page} 页`);
      button.onclick = action(() => viewport ? viewport.jump(page) : content.querySelector('mark')?.scrollIntoView());
      $('reader-footer').append(button);
    }
    if (deferHints) {
      $('start-hints').hidden = !(profile.reading_hints && profile.reading_available && profile.fields.question);
    } else {
      hints.open(paper, profile);
    }
    if (source) {
      // A single citation can have anchors on pages outside the viewport.
      const quoted = await Promise.all(targets.map(n => viewport?.page(n) || readerPages[0] || load(n)))
        .catch(error => { if (!signal.aborted) throw error; });
      if (signal.aborted) return;
      const pagesByNumber = new Map(quoted.filter(Boolean).map(p => [p.page, Array.from(p.text)]));
      const anchors = locations.map(r => ({page: r.page, start: r.start,
        quote: pagesByNumber.get(r.page)?.slice(r.start, r.end).join('') || ''})).filter(a => a.quote.trim());
      if (anchors.length === locations.length && anchors.length) notes.edit(anchors, instance.claim, source);
    }
  }
  function expand(value) {
    $('reader').classList.toggle('expanded', value);
    $('expand-reader').setAttribute('aria-pressed', String(value));
    $('expand-reader').textContent = value ? '退出放大' : '放大阅读';
    layoutChanged();
  }
  $('close-reader').onclick = () => {
    readerRequest++;
    release();
    $('reader').hidden = true;
    document.body.classList.remove('reading');
    $('reader-content').replaceChildren();
    expand(false);
    closed();
    if (returnFocus?.isConnected) returnFocus.focus({preventScroll: true});
    else $('toggle-sidebar').focus({preventScroll: true});
  };
  $('expand-reader').onclick = () => expand(!$('reader').classList.contains('expanded'));
  document.addEventListener('selectionchange', () => {
    const selection = window.getSelection();
    if (!selection.rangeCount || !$('reader-content').contains(selection.anchorNode) || !$('reader-content').contains(selection.focusNode)) return;
    selectedPassage = selection.toString().trim();
    selectedAnchors = selectedPassage ? selectionAnchors(selection.getRangeAt(0), viewport?.visible() || readerPages, textOffsets) : [];
    $('annotate').disabled = !selectedAnchors.length;
    $('ask-selection').disabled = !selectedPassage;
  });
  $('start-hints').onclick = action(async () => {
    const request = readerRequest;
    const profile = await api('/api/profile');
    if (request !== readerRequest) return;
    $('start-hints').hidden = true;
    hints.open(readerPaper, profile);
  });
  $('annotate').onmousedown = event => event.preventDefault();
  $('annotate').onclick = () => notes.edit(selectedAnchors);
  $('ask-selection').onmousedown = event => event.preventDefault();
  $('ask-selection').onclick = () => {
    if (!selectedPassage || !readerPaper) return;
    if ($('question').disabled) {
      $('reader-hint').textContent = '请等待当前问题处理完成，或在新会话中提问。';
      return;
    }
    if (paperScope() && !paperScope().includes(readerPaper.id)) {
      $('reader-hint').textContent = '这篇论文不在当前会话范围内，请在论文库重新选择或新建会话。';
      return;
    }
    if (selectedPassage.length > 9000) {
      $('reader-hint').textContent = '选中的内容过长，请缩小到需要讨论的段落。';
      return;
    }
    const question = `关于论文《${readerPaper.title}》的以下原文：\n“${selectedPassage}”\n\n请解释这段话。`;
    expand(false);
    setView('chat');
    if (!insert(question)) return;
    if (matchMedia('(max-width: 820px)').matches) $('close-reader').click();
    $('question').focus();
  };
  return {openPaper, openReference, hints, refreshNotes: notes.changed};
}
