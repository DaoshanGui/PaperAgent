import {$, el, notify, api, action} from './ui.js';
import {state, pending} from './state.js';
import {watchJob, cancelButton} from './jobs.js';

export function createLibrary({setView, openPaper, loadStatus, updated}) {
  const streams = new Map();
  let revision = 0;
  let paperRequest = 0;
  async function loadPapers(refreshHome = true) {
    const request = ++paperRequest;
    const data = await api('/api/papers');
    if (request !== paperRequest) return;
    state.papers = data;
    $('paper-count').textContent = state.papers.length;
    renderPapers();
    if (refreshHome) updated();
  }
  function renderPapers() {
    const search = $('paper-search').value.trim().toLocaleLowerCase();
    const filtered = state.papers.filter(p => p.title.toLocaleLowerCase().includes(search));
    $('library-heading').textContent = `全部文档 · ${state.papers.length}`;
    $('paper-list').replaceChildren(...filtered.map((paper) => {
      const card = el('li', 'paper-card');
      const meta = el('div', 'paper-meta');
      const indexState = paper.index_status === 'stale' ? '原文已变化，暂停检索'
        : paper.indexed ? '已加入检索' : !paper.has_text ? '缺少正文'
        : paper.index_status === 'skipped' ? '无有效段落' : '未加入检索';
      meta.append(el('span', '', paper.format.toUpperCase() || '原文未下载'), el('span', '', indexState));
      const open = el('button', 'secondary', paper.has_original ? '阅读原文 ↗' : '查看来源 ↗');
      open.onclick = action(() => openPaper(paper));
      card.append(meta, el('h3', '', paper.title), el('p', '', [paper.venue, paper.published].filter(Boolean).join(' · ') || '本地文档'), open);
      return card;
    }));
    if (!filtered.length) $('paper-list').append(el('li', 'empty', search ? '没有匹配的论文。' : '论文库还是空的。导入第一份文档，或按 README 下载示例论文后点击“更新检索索引”。'));
  }
  async function refresh() {
    await Promise.all([loadPapers(), loadStatus()]);
  }
  async function loadLibraryJobs() {
    const request = ++revision;
    const jobs = await api('/api/library/jobs');
    if (request !== revision) return;
    const active = jobs.filter(pending);
    $('rollback').disabled = $('rebuild').disabled = active.length > 0;
    // The server runs one library task at a time. Avoid a stream per uploaded file.
    const current = active.find(job => job.status === 'running')
      || active.findLast(job => job.kind === 'rollback') || active.at(-1);
    for (const [id, stream] of streams) {
      if (id !== current?.id) { stream.close(); streams.delete(id); }
    }
    if (current && !streams.has(current.id)) {
      streams.set(current.id, watchJob(current.id, loadLibraryJobs));
    }
    $('import-jobs').replaceChildren(...jobs.filter((job, i) => i < 4 || pending(job)).map(job => {
      const label = job.kind === 'index' ? '更新索引' : job.kind === 'rollback' ? '回滚索引' : '导入文档';
      const text = job.status === 'queued' ? '已排队' : job.status === 'running' ? '正在处理…' : job.error || job.result?.message;
      const item = el('div', 'job-note' + (job.error ? ' error' : ''), label + ' · ' + text);
      if (pending(job)) item.append(cancelButton(job, loadLibraryJobs));
      return item;
    }));
    if (!active.length) await refresh();
    else if (!state.papers.length) await loadPapers();
  }
  async function importFiles(files) {
    notify();
    try {
      for (const file of files) {
        if (file.size > 50 * 1024 * 1024) throw new Error(`${file.name} 超过 50 MB。`);
        const body = new FormData();
        body.append('file', file);
        await api('/api/papers', {method: 'POST', body});
      }
    } finally {
      $('upload').value = '';
      await loadLibraryJobs();
    }
  }
  $('show-library').onclick = action(async () => { setView('library'); await loadLibraryJobs(); });
  window.addEventListener('focus', action(() => state.activeView === 'library' && loadLibraryJobs()));
  $('paper-search').oninput = renderPapers;
  $('upload').onchange = action(event => importFiles([...event.target.files]));
  $('dropzone').ondragover = (event) => { event.preventDefault(); $('dropzone').classList.add('drag'); };
  $('dropzone').ondragleave = () => $('dropzone').classList.remove('drag');
  $('dropzone').ondrop = action(async (event) => { event.preventDefault(); $('dropzone').classList.remove('drag'); await importFiles([...event.dataTransfer.files]); });
  $('rollback').onclick = action(async () => {
    if (!confirm('切换到上一版检索索引？原文和笔记都会保留，新加入的论文可能暂时无法检索。')) return;
    $('rollback').disabled = true;
    try { await api('/api/library/index/rollback', {method: 'POST'}); }
    finally { await loadLibraryJobs(); }
  });
  $('rebuild').onclick = action(async () => {
    $('rebuild').disabled = true;
    try { await api('/api/library/index', {method: 'POST'}); }
    finally { await loadLibraryJobs(); }
  });
  return {refresh, loadPapers};
}
