// A single workspace per browser tab. The reader and conversation own their transient state.
export const state = {
  sessionId: null,
  sessions: [],
  workspaceId: null,
  activeView: 'chat',
  papers: [],
};

export const paperScope = () => state.sessions.find(s => s.id === state.sessionId)?.paper_ids;
export const searchable = paper => !!paper?.indexed && paper.index_status !== 'stale';
export const pending = job => ['queued', 'running'].includes(job.status);

// A queued job may have a later neighbour that has already been cancelled.
// Re-fetch from the first unsettled row, even in that case.
export function stablePrefix(turns) {
  const index = turns.findIndex(pending);
  return index < 0 ? turns.length : index;
}

// Storage can be denied or full. Keep unsaved changes in this tab in that case.
const fallback = new Map();
export function read(key) {
  if (fallback.has(key)) return fallback.get(key);
  try { return localStorage.getItem(key); }
  catch { return null; }
}
export function write(key, value) {
  try {
    if (value == null) localStorage.removeItem(key);
    else localStorage.setItem(key, value);
    fallback.delete(key);
    return true;
  } catch {
    fallback.set(key, value);
    return false;
  }
}
export const workspaceKey = name => `paperagent:${state.workspaceId}:${name}`;
