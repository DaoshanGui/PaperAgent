import {$, el, notify, api, action} from './ui.js';
import {state, pending} from './state.js';
import {createCollection} from './collection.js';
import {watchJob, cancelButton} from './jobs.js';

export function createLibrary({setView, openPaper, loadStatus, updated, ask}) {
  const streams = new Map();
  let revision = 0;
  let paperRequest = 0;
  const collection = createCollection({openPaper, ask, refreshLibrary: refresh, saved(data) {
    // Ignore any earlier GET that could roll this edit back in the UI.
    paperRequest++;
    const current = state.papers.find(p => p.id === data.id);
    if (current) Object.assign(current, data);
    collection.refresh();
  }});
  async function loadPapers(refreshHome = true) {
    const request = ++paperRequest;
    const data = await api('/api/papers');
    if (request !== paperRequest) return;
    state.papers = data;
    $('paper-count').textContent = state.papers.length;
    collection.refresh();
    if (refreshHome) updated();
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
  function choose(ids) {
    collection.select(ids);
    $('show-library').click();
  }
  return {refresh, loadPapers, choose};
}
