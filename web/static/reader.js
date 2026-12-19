import {notebook, selectionAnchors, endOf} from './notes.js';
import {readingHints} from './profile.js';
import {pdfViewport} from './viewport.js';
import {state} from './state.js';
import {$, el, api, action, notify} from './ui.js';

export function createReader({setView}) {
  let readerPaper = null;
  let selectedPassage = '';
  let readerRequest = 0;
  let readerPages = [], selectedAnchors = [];
  let textOffsets = new WeakMap();
  const notes = notebook({el, api, action, refresh: (paper, anchors = []) =>
    openPaper(paper, [], anchors.map(a => ({page: a.page, start: a.start, end: endOf(a)})))});
  const hints = readingHints({el, api, locate: action((paper, link) =>
    openPaper(paper, [], [{page: link.page, start: link.start, end: endOf(link)}]))});
  let viewport, requests;
  function release() {
    viewport?.close();
    viewport = null;
    requests?.abort();
    hints.close();
    readerPages = [];
    selectedAnchors = [];
    textOffsets = new WeakMap();
  }
  async function openReference(ref, instance = null, jobId = null) {
    const paper = state.papers.find(p => p.id === ref.paper_id) || ref;
    const owner = {...paper, id: ref.paper_id};
    const source = jobId ? {job_id: jobId, citation_id: instance.id} : null;
    await openPaper(owner, [], instance?.locations || [], instance, source);
  }
  function externalLink(href, text) {
    const link = el('a', '', text);
    link.href = href;
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    return link;
  }
  async function openPaper(paper, pages = [], locations = [], instance = null, source = null) {
    const request = ++readerRequest;
    release();
    requests = new AbortController();
    const signal = requests.signal;
    readerPaper = paper;
    notes.reset(paper);
    $('annotate').disabled = true;
    selectedPassage = '';
    $('ask-selection').disabled = true;
    $('reader-title').textContent = paper.title;
    $('reader-content').replaceChildren();
    $('reader-footer').replaceChildren();
    $('reader').hidden = false;
    document.body.classList.add('reading');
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
      note.stale = note.document_version && note.document_version !== documentData.document_version;
    }
    notes.display(items);
    const saved = items.filter(note => !note.stale).flatMap(note =>
      note.anchors.map(a => ({page: a.page, start: a.start, end: endOf(a)})));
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
      const ranges = locations.filter(l => l.page === page.page).sort((a,b) => a.start - b.start);
      const noted = saved.filter(a => a.page === page.page);
      const within = (ranges, offset) => ranges.some(r => r.start <= offset && offset < r.end);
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
          const highlighted = ranges.some(r => char.offset >= r.start && char.offset < r.end);
          const span = el(highlighted ? 'mark' : 'span', 'pdf-char', char.text);
          const windowStart = char.offset - char.offset % profile.window_chars;
          if (windowStart !== lastWindow) { span.dataset.windowStart = windowStart; lastWindow = windowStart; }
          if (within(noted, char.offset)) span.classList.add('annotated');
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
        const chars = Array.from(page.text);
        const windows = Array.from({length: Math.ceil(chars.length / profile.window_chars)}, (_, i) => i * profile.window_chars);
        const stops = [...new Set([...windows, chars.length, ...[...ranges, ...noted].flatMap(r => [r.start, r.end])])].sort((a,b) => a-b);
        for (let i = 1; i < stops.length; i++) {
          const start = stops[i-1];
          const node = document.createTextNode(chars.slice(start, stops[i]).join(''));
          textOffsets.set(node, start);
          const part = el(within(ranges, start) ? 'mark' : 'span', within(noted, start) ? 'annotated' : '');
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
    const targets = [...new Set(locations.map(l => l.page).concat(pages))];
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
    for (const page of targets) {
      const button = el('button', 'secondary', `第 ${page} 页`);
      button.onclick = action(() => viewport ? viewport.jump(page) : content.querySelector('mark')?.scrollIntoView());
      $('reader-footer').append(button);
    }
    hints.open(paper, profile);
    if (source) {
      // A single citation can have anchors on pages outside the viewport.
      const quoted = await Promise.all(targets.map(n => viewport?.page(n) || readerPages[0] || load(n)))
        .catch(error => { if (!signal.aborted) throw error; });
      if (signal.aborted) return;
      const pagesByNumber = new Map(quoted.filter(Boolean).map(p => [p.page, Array.from(p.text)]));
      const anchors = locations.map(r => ({page: r.page, start: r.start,
        quote: pagesByNumber.get(r.page)?.slice(r.start, r.end).join('') || ''})).filter(a => a.quote.trim());
      if (anchors.length === locations.length && anchors.length) notes.edit(anchors, instance.claim, null, source);
    }
  }
  $('close-reader').onclick = () => {
    readerRequest++;
    release();
    $('reader').hidden = true;
    document.body.classList.remove('reading');
    $('reader-content').replaceChildren();
  };
  $('expand-reader').onclick = () => {
    const expanded = $('reader').classList.toggle('expanded');
    $('expand-reader').textContent = expanded ? '返回侧栏' : '放大阅读';
  };
  document.addEventListener('selectionchange', () => {
    const selection = window.getSelection();
    if (!selection.rangeCount || !$('reader-content').contains(selection.anchorNode) || !$('reader-content').contains(selection.focusNode)) return;
    selectedPassage = selection.toString().trim();
    selectedAnchors = selectedPassage ? selectionAnchors(selection.getRangeAt(0), viewport?.visible() || readerPages, textOffsets) : [];
    $('annotate').disabled = !selectedAnchors.length;
    $('ask-selection').disabled = !selectedPassage;
  });
  $('annotate').onmousedown = event => event.preventDefault();
  $('annotate').onclick = () => notes.edit(selectedAnchors);
  $('ask-selection').onclick = () => {
    if (!selectedPassage || !readerPaper) return;
    if (selectedPassage.length > 9000) { notify('选中的内容过长，请缩小到需要讨论的段落。'); return; }
    setView('chat');
    $('reader').classList.remove('expanded');
    $('expand-reader').textContent = '放大阅读';
    $('question').value = `关于论文《${readerPaper.title}》的以下原文：\n“${selectedPassage}”\n\n请解释这段话。`;
    $('question').focus();
  };
  return {openPaper, openReference, hints};
}
