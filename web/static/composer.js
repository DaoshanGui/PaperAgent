import {$, notify} from './ui.js';
import {state, read, write, workspaceKey, paperScope} from './state.js';

const key = id => workspaceKey('draft:' + (id || 'home'));

export function createComposer() {
  const input = $('question');
  const status = $('draft-status');
  function resize() {
    input.style.height = 'auto';
    if (input.value && input.scrollHeight) input.style.height = input.scrollHeight + 'px';
  }
  function save(id, value) {
    const stored = write(key(id), value || null);
    if (id === state.sessionId) {
      status.textContent = !value ? '' : stored ? '草稿已保存' : '仅暂存于本页';
      status.title = stored ? '草稿只保存在此浏览器中' : '浏览器存储不可用，刷新后可能丢失';
    }
  }
  function hasDraft(id) { return !!read(key(id)); }
  function restore() {
    input.value = read(key(state.sessionId)) || '';
    $('online-enabled').checked = !paperScope() && read('paperagent-online') === 'true';
    status.textContent = input.value ? '已恢复草稿' : '';
    resize();
  }
  function change() {
    resize();
    save(state.sessionId, input.value);
  }
  function insert(text) {
    if (input.disabled) { notify('请等待当前操作完成后再填入问题。'); return false; }
    if (text.length > input.maxLength) { notify('问题过长，请缩小选中的原文范围。'); return false; }
    if (input.value.trim() && input.value !== text && !confirm('用选中的问题替换当前草稿？')) return false;
    input.value = text;
    change();
    input.focus();
    return true;
  }
  // When the server creates a session for the first question, move the draft
  // before posting. A rejected message must still be editable after a reload.
  function moveToSession(id) {
    save(id, input.value);
    if (read(key(null)) === input.value) save(null, '');
  }
  function clear(id, original) {
    if (original === undefined || read(key(id)) === original) save(id, '');
    if (id === state.sessionId) restore();
  }
  function update({changing, submitting, pending, unavailable}) {
    const busy = changing || submitting || pending;
    input.disabled = busy;
    $('send').disabled = busy || unavailable;
    $('online-enabled').disabled = busy || !!paperScope();
    $('change-scope').disabled = $('leave-scope').disabled = changing || submitting;
    $('new-session').disabled = $('delete-session').disabled = changing || submitting;
    $('composer-hint').textContent = changing ? '正在打开会话…' : busy ? '正在处理本轮问题…' : 'Enter 发送 · Shift + Enter 换行';
  }
  $('online-enabled').checked = read('paperagent-online') === 'true';
  $('online-enabled').onchange = () => write('paperagent-online', String($('online-enabled').checked));
  input.oninput = change;
  input.onkeydown = event => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
      event.preventDefault();
      $('composer').requestSubmit();
    }
  };
  window.addEventListener('resize', resize);
  return {insert, restore, clear, moveToSession, update, resize, hasDraft};
}
