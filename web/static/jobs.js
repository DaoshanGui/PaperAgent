import {action, api, el, notify} from './ui.js';
import {pending} from './state.js';

export function cancelButton(job, refresh) {
  const button = el('button', 'secondary cancel-job', '取消任务');
  button.onclick = action(async () => {
    button.disabled = true;
    try {
      await api('/api/jobs/' + job.id + '/cancel', {method: 'POST'});
      await refresh();
    }
    finally { button.disabled = false; }
  });
  return button;
}

// One live connection per active job. A broken stream only probes that job,
// and reconnects with the server's latest snapshot. No idle timer.
export function watchJob(id, complete, snapshot = () => {}) {
  const url = '/api/jobs/' + id;
  let source, timer, closed = false, delay = 800;
  function close() {
    closed = true;
    source?.close();
    clearTimeout(timer);
  }
  function retry() {
    if (closed) return;
    source?.close();
    clearTimeout(timer);
    timer = setTimeout(probe, delay);
    delay = Math.min(delay * 2, 10000);
  }
  async function finish() {
    if (closed) return;
    source?.close();
    try {
      await complete();
      close();
    } catch (error) {
      if (error.status === 404) { close(); notify(error.message); }
      else retry();
    }
  }
  async function probe() {
    if (closed) return;
    try {
      const job = await api(url);
      if (!pending(job)) return finish();
      if (window.EventSource) connect();
      else retry();
    } catch (error) {
      if (error.status === 404) return finish();
      retry();
    }
  }
  function connect() {
    if (closed) return;
    source = new EventSource(url + '/events?brief=true');
    source.addEventListener('snapshot', event => {
      if (!closed) snapshot(JSON.parse(event.data));
    });
    source.addEventListener('complete', finish);
    source.onerror = retry;
  }
  if (window.EventSource) connect();
  else retry();
  return {close};
}
