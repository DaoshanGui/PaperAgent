import {appearance} from './appearance.js';
import {backupCenter} from './backup.js';
import {usageCenter, displayMode} from './usage-center.js';
import {projects} from './projects.js';
import {$, el, notify, api, action} from './ui.js';
import {state, write} from './state.js';
import {profileEditor} from './profile.js';
import {createChat} from './chat.js';
import {createReader} from './reader.js';
import {createNoteActions} from './notes.js';
import {createNoteCenter} from './note-center.js';
import {createLibrary} from './library.js';
import {navigation} from './navigation.js';
import {icon} from './icons.js';

document.body.replaceChildren($('workspace-shell').content);
for (const node of document.querySelectorAll('[data-icon]')) node.prepend(icon(node.dataset.icon));

document.addEventListener('click', event => event.target.closest('[data-dismiss]')?.closest('dialog')?.close());
let profileRequest = 0;
const editor = profileEditor({api, el, action, changed: profileChanged});
const noteActions = createNoteActions((paper, change) => {
  chat.home.refresh();
  return Promise.all([refreshNotes(paper), center.changed(change)]);
});
const {openPaper, openReference, hints, refreshNotes} = createReader({
  noteActions, setView, insert: text => chat.insert(text),
  changed: () => nav.dismiss(),
  closed: () => chat.home.refresh()
});
// Quick links are local even when automatic reading hints are enabled in the library.
const previewPaper = (paper, options) => openPaper(paper, {...options, deferHints: true});
const library = createLibrary({setView, openPaper, loadStatus, updated: () => chat.refreshPapers(),
  ask: ids => chat.newSession(ids)});
const chat = createChat({setView, openPaper: previewPaper, openReference, showProfile, profileChanged, refreshLibrary: library.refresh, choose: library.choose});
const center = createNoteCenter({setView, openPaper: previewPaper, actions: noteActions});
const nav = navigation({selectSession: chat.selectSession, openPaper: previewPaper, searchNotes: center.open});

projects({chat, openPaper:previewPaper, dismiss:nav.dismiss});
usageCenter(nav.dismiss);
backupCenter(nav.dismiss);

function setView(view) {
  state.activeView = view;
  const titles = {chat: '工作台', library: '论文库', notes: '笔记中心', profile: '个人档案'};
  for (const name of Object.keys(titles)) {
    $(name + '-view').hidden = name !== view;
    const active = name === view && !(name === 'chat' && state.sessionId);
    $('show-' + name).classList.toggle('active', active);
    $('show-' + name).setAttribute('aria-current', active ? 'page' : 'false');
  }
  const current = view === 'chat' && state.sessionId;
  $('page-title').textContent = (current && state.sessions.find(s => s.id === current)?.title) || titles[view];
  $('delete-session').hidden = !current;
  $('edit-session').hidden = !current;
  $('session-metrics').open = false;
  $('session-metrics').hidden = !current || !$('session-metrics-content').children.length;
  $('corpus-status').hidden = !!current;
  $('citation-preview').hidden = true;
  nav.dismiss();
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
  write('paperagent-profile-change', String(Date.now()));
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
  if (state.workspaceId && state.workspaceId !== value.workspace_id) {
    location.reload();
    return;
  }
  state.workspaceId = value.workspace_id;
  $('model-label').textContent = value.model;
  displayMode(value.usage_mode);
  $('rollback').hidden = !value.can_rollback;
  const states = {ready: '检索已就绪', missing: '尚未建立索引', incomplete: '索引不完整', stale: '索引需要更新', error: '索引检查失败'};
  $('corpus-status').textContent = states[value.corpus_status] || value.corpus_status;
  $('corpus-status').classList.toggle('ready', value.corpus_status === 'ready');
  if (!value.api_key_ready) notify('模型问答需要 API 密钥。可以先编辑个人档案、导入和阅读论文，再在项目 .env 中填写密钥并重启服务。');
}
$('show-profile').onclick = action(showProfile);
action(async () => {
  await Promise.all([loadStatus(), library.loadPapers(false).catch(error => notify(error.message))]);
  appearance(nav.dismiss);
  await chat.start();
})();
