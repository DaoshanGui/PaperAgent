import {$, el, notify, api, action} from './ui.js';
import {state} from './state.js';
import {profileEditor} from './profile.js';
import {createChat} from './chat.js';
import {createReader} from './reader.js';
import {createLibrary} from './library.js';

document.body.replaceChildren(document.getElementById('workspace-shell').content);
let profileRequest = 0;
const editor = profileEditor({api, el, action, changed: profileChanged});
const {openPaper, openReference, hints} = createReader({setView});
const library = createLibrary({setView, openPaper, loadStatus});
const chat = createChat({setView, openReference, showProfile, profileChanged, refreshLibrary: library.refresh});

function setView(view) {
  state.activeView = view;
  const titles = {chat: '问答空间', library: '论文库', profile: '个人档案'};
  for (const name of Object.keys(titles)) {
    $(name + '-view').hidden = name !== view;
    $('show-' + name).classList.toggle('active', name === view);
  }
  $('page-title').textContent = titles[view];
  $('delete-session').hidden = view !== 'chat' || !state.sessionId;
}
async function refreshProfile() {
  if (state.activeView !== 'profile' && $('reader').hidden) return;
  const request = ++profileRequest;
  const data = await api('/api/profile');
  if (request !== profileRequest) return;
  if (state.activeView === 'profile') editor.display(data);
  hints.refresh(data);
}
function profileChanged() {
  localStorage.setItem('paperagent-profile-change', String(Date.now()));
  return refreshProfile();
}
window.addEventListener('storage', action(e => e.key === 'paperagent-profile-change' && refreshProfile()));
window.addEventListener('focus', action(refreshProfile));
async function showProfile() {
  if (!$('reader').hidden) $('close-reader').click();
  setView('profile');
  await refreshProfile();
}
async function loadStatus() {
  const value = await api('/api/status');
  $('model-label').textContent = value.model;
  $('rollback').hidden = !value.can_rollback;
  const states = {ready: '检索已就绪', missing: '尚未建立索引', incomplete: '索引不完整', stale: '索引需要更新', error: '索引检查失败'};
  $('corpus-status').textContent = states[value.corpus_status] || value.corpus_status;
  if (!value.api_key_ready) notify('模型问答需要 API 密钥。你可以先编辑个人档案、导入和阅读论文，再在项目 .env 中填写密钥并重启服务。');
}
$('show-profile').onclick = action(showProfile);
function setSidebar(collapsed) {
  document.body.classList.toggle('sidebar-collapsed', collapsed);
  $('toggle-sidebar').setAttribute('aria-expanded', String(!collapsed));
  $('toggle-sidebar').title = collapsed ? '展开会话栏' : '收起会话栏';
  localStorage.setItem('paperagent-sidebar-collapsed', String(collapsed));
}
setSidebar(localStorage.getItem('paperagent-sidebar-collapsed') === 'true');
$('toggle-sidebar').onclick = () => setSidebar(!document.body.classList.contains('sidebar-collapsed'));

action(async () => {
  try { await library.refresh(); }
  finally { await chat.start(); }
})();
