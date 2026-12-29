import {$, el, api, action, download} from './ui.js';
import {icon} from './icons.js';

function control(name, title, symbol) {
  const button = el('button', name, title);
  button.prepend(icon(symbol));
  return button;
}

function publication(paper) {
  const head = el('th', 'evidence-paper');
  head.scope = 'rowgroup';
  const number = paper.number ? '[' + paper.number + '] ' : '';
  head.append(el('strong', '', number + paper.title));
  if (paper.number) {
    const detail = el('details', 'citation-detail');
    detail.append(el('summary', '', '引用格式'), el('p', '', paper.citation));
    const copy = control('copy-citation', '复制引用', 'copy');
    copy.onclick = async () => {
      try {
        await navigator.clipboard.writeText(paper.citation);
        if (copy.isConnected) $('evidence-status').textContent = '已复制引用 ' + number;
      } catch {
        detail.open = true;
        if (copy.isConnected) $('evidence-status').textContent = '请选中引用文字复制。';
      }
    };
    head.append(detail, copy);
  }
  return head;
}

function passages(entry) {
  const details = el('details', 'evidence-passages');
  const label = [...new Set(entry.passages.map(p => p.page))].join('、');
  const summary = el('summary', '', '第 ' + label + ' 页');
  const snippet = el('span', 'evidence-snippet', entry.passages[0].quote.trim());
  details.append(summary);
  for (const item of entry.passages) {
    const quote = el('blockquote', '', item.quote);
    if (entry.passages.length > 1) quote.prepend(el('small', '', '第 ' + item.page + ' 页'));
    details.append(quote);
  }
  const container = el('div', 'evidence-preview');
  // Keep a short preview visible even when the full passages are collapsed.
  container.append(details, snippet);
  return container;
}

function tableFor(papers, turn, openReference) {
  const table = el('table', 'evidence-table');
  table.setAttribute('aria-labelledby', 'evidence-heading');
  const headings = table.createTHead().insertRow();
  for (const text of ['论文', '回答中的结论', '原文依据']) {
    const th = el('th', '', text);
    th.scope = 'col';
    headings.append(th);
  }
  for (const paper of papers) {
    const group = table.createTBody();
    const head = publication(paper);
    const ref = turn.result.references.find(r => r.number === paper.number);
    if (ref?.has_original && !paper.entries.some(e => e.passages.length)) {
      const open = control('read-paper', '打开论文', 'paper');
      open.onclick = action(() => {
        $('evidence-dialog').close();
        return openReference(ref, {precision: 'paper'}, null, {deferHints: true});
      });
      head.append(open);
    }
    const line = () => {
      const row = group.insertRow();
      if (!group.querySelector('th')) row.append(head);
      return row;
    };
    for (const entry of paper.entries) {
      const row = line(), assertion = row.insertCell(), evidence = row.insertCell();
      assertion.append(el('span', entry.verified ? 'verified' : 'unconfirmed',
        entry.verified === null ? '无核验记录' : entry.verified ? '已核验' : '未通过核验'), el('p', '', entry.claim || '未保留结论'));
      if (entry.joint) assertion.append(el('small', 'evidence-joint', entry.joint));
      if (!entry.passages.length) {
        evidence.append(el('span', 'evidence-notice', entry.notice));
        continue;
      }
      evidence.append(passages(entry));
      const instance = turn.result.citations?.find(c => c.id === entry.citation_id && c.number === paper.number);
      if (!ref || !instance) continue;
      const open = save => action(() => {
        $('evidence-dialog').close();
        return openReference(ref, instance, save ? turn.id : null, {deferHints: true});
      });
      const read = control('read-evidence', '查看原文', 'locate');
      const note = control('note-evidence', '存笔记', 'bookmark');
      read.onclick = open(false);
      note.onclick = open(true);
      evidence.append(read, note);
    }
    if (paper.notice || paper.gaps.length) {
      const cell = line().insertCell();
      cell.colSpan = 2;
      cell.className = 'evidence-notice';
      cell.textContent = paper.notice || '尚缺证据';
      if (paper.gaps.length) cell.append(el('p', '', '待核对　' + paper.gaps.join('、')));
    }
    head.rowSpan = group.rows.length;
  }
  return table;
}

let current;
async function show(turn, openReference) {
  const dialog = $('evidence-dialog'), body = $('evidence-body'), status = $('evidence-status');
  current?.abort();
  const controller = current = new AbortController();
  const {signal} = controller;
  const path = '/api/jobs/' + encodeURIComponent(turn.id) + '/evidence';
  $('evidence-count').textContent = status.textContent = '';
  $('evidence-exports').hidden = true;
  $('close-evidence').onclick = () => dialog.close();
  dialog.onclose = () => {
    if (dialog.open) return;
    controller.abort();
    body.replaceChildren();
  };
  body.replaceChildren(el('p', 'empty', '正在读取已保存的依据…'));
  dialog.showModal();
  try {
    const {papers} = await api(path, {signal});
    if (signal.aborted) return;
    if (!papers.length) {
      body.replaceChildren(el('p', 'empty', '这轮回答没有关联论文。'));
      return;
    }
    const entries = papers.flatMap(p => p.entries);
    const gaps = papers.filter(p => (!p.number && !p.outside_task) || p.gaps.length).length;
    $('evidence-count').textContent = papers.length + ' 篇论文 · ' + entries.length + ' 处引用'
      + (gaps ? ' · ' + gaps + ' 篇待核对' : '');
    body.replaceChildren(el('p', 'evidence-question', turn.question), tableFor(papers, turn, openReference));
    body.scrollTop = 0;
    $('evidence-exports').hidden = false;
    status.textContent = '导出本轮材料';
    const files = {markdown: 'evidence.md', csv: 'evidence.csv', bibtex: 'references.bib'};
    for (const button of $('evidence-exports').querySelectorAll('button')) {
      const format = button.dataset.format;
      button.disabled = format === 'bibtex' && !papers.some(p => p.number);
      button.onclick = async () => {
        button.disabled = true;
        try {
          await download(path + '/export', {format}, 'PaperAgent-' + files[format], signal);
          if (!signal.aborted) status.textContent = '已导出 ' + button.textContent;
        } catch (error) {
          if (!signal.aborted) status.textContent = error.message;
        } finally {
          if (!signal.aborted) button.disabled = false;
        }
      };
    }
  } catch (error) {
    if (!signal.aborted) body.replaceChildren(el('p', 'empty', error.message));
  }
}

export function compareButton(turn, openReference) {
  const button = control('compare-evidence', '证据对照与导出', 'compare');
  button.setAttribute('aria-haspopup', 'dialog');
  button.onclick = action(() => show(turn, openReference));
  return button;
}
