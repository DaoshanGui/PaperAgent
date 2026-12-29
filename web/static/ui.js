const $ = (id) => document.getElementById(id);
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function notify(message = '') {
  $('notice').textContent = message;
  $('notice').hidden = !message;
}
async function request(path, options = {}) {
  const headers = {'X-PaperAgent': 'workspace', ...options.headers};
  if (options.body && !(options.body instanceof FormData)) headers['Content-Type'] = 'application/json';
  const response = await fetch(path, {...options, headers});
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    const error = new Error(typeof data.detail === 'string' ? data.detail : `请求失败（${response.status}）`);
    error.status = response.status;
    throw error;
  }
  return response;
}
async function api(path, options) {
  const response = await request(path, options);
  return response.json();
}
export async function download(path, payload, filename, signal) {
  const response = await request(path, {method: 'POST', body: JSON.stringify(payload), signal});
  const url = URL.createObjectURL(await response.blob());
  const link = el('a');
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function action(fn) {
  return async (...args) => {
    try { return await fn(...args); }
    catch (error) { notify(error.message); }
  };
}
export {$, el, notify, api, action, request};
