// A single workspace per browser tab. The reader and conversation own their transient state.
export const state = {
  sessionId: localStorage.getItem('paperagent-session'),
  activeView: 'chat',
  papers: [],
};

export const pending = job => ['queued', 'running'].includes(job.status);

// A queued job may have a later neighbour that has already been cancelled.
// Re-fetch from the first unsettled row, even in that case.
export function stablePrefix(turns) {
  const index = turns.findIndex(pending);
  return index < 0 ? turns.length : index;
}
