import {$, el, api, action} from './ui.js';
import {icon} from './icons.js';
import {compareButton} from './research.js';
import {paperScope} from './state.js';
import {copyActions} from './copy.js';

let current, timer;
function dismiss() {
  clearTimeout(timer);
  current?.abort();
  current = null;
  $('citation-preview').hidden = true;
}

function pageLabel(instance) {
  const pages = [...new Set(instance?.locations?.map(r => r.page))];
  return pages.length ? '第 ' + pages.join('、') + ' 页' : '仅定位到论文';
}

// Preview only the cited original. Never mount a reader or request a reading hint.
async function preview(button, ref, instance) {
  dismiss();
  const box = $('citation-preview');
  const excerpt = el('p');
  box.replaceChildren(el('strong', '', ref.title), el('small', '', pageLabel(instance)), excerpt);
  box.hidden = false;
  const place = () => {
    const rect = button.getBoundingClientRect();
    box.style.left = Math.max(12, Math.min(innerWidth - box.offsetWidth - 12, rect.left - 24)) + 'px';
    const above = rect.top - box.offsetHeight - 8;
    box.style.top = (above > 8 ? above : Math.min(innerHeight - box.offsetHeight - 8, rect.bottom + 8)) + 'px';
  };
  place();
  if (!ref.has_original || !instance?.document_version || !instance.locations?.length) return;
  current = new AbortController();
  const {signal} = current;
  const {page, start, end} = instance.locations[0];
  const path = '/api/papers/' + encodeURIComponent(ref.paper_id) + '/reader/preview/' + page;
  const params = new URLSearchParams({version: instance.document_version, start, end});
  try {
    const data = await api(path + '?' + params, {signal});
    if (signal.aborted) return;
    excerpt.textContent = data.text.trim();
    if (data.truncated || instance.locations.length > 1) excerpt.append(' …');
  } catch (error) {
    if (signal.aborted) return;
    excerpt.textContent = error.status === 409 ? '原文版本已变化。' : '暂时无法预览原文。';
  }
  place();
}

function bindCitation(button, ref, instance, openReference) {
  const show = () => {
    clearTimeout(timer);
    timer = setTimeout(() => {
      if (button.isConnected && button.offsetWidth) preview(button, ref, instance);
    }, 180);
  };
  button.setAttribute('aria-label', `查看《${ref.title}》· ${pageLabel(instance)}`);
  button.setAttribute('aria-describedby', 'citation-preview');
  button.onpointerenter = event => { if (event.pointerType !== 'touch') show(); };
  button.onpointerleave = button.onblur = dismiss;
  button.onfocus = () => { if (button.matches(':focus-visible')) show(); };
  button.onclick = action(() => {
    dismiss();
    return openReference(ref, instance || {precision: 'paper'});
  });
}
window.addEventListener('resize', dismiss);
document.addEventListener('scroll', dismiss, true);
document.addEventListener('keydown', e => { if (e.key === 'Escape') dismiss(); });

function bibliography(turn, openReference, entries) {
  const references = el('div', 'references');
  const heading = el('div', 'references-heading');
  heading.append(el('h3', '', '参考文献 · ' + turn.result.references.length), compareButton(turn, openReference));
  references.append(heading);
  for (const ref of turn.result.references) {
    const card = el('div', 'reference-card');
    const button = el('button', 'reference', `[${ref.number}]  ${ref.title}`);
    const meta = [ref.venue, ref.published, ref.has_original ? '查看原文 ↗' : '查看来源 ↗'];
    button.append(el('small', '', meta.filter(Boolean).join(' · ')));
    button.onclick = action(() => openReference(ref));
    card.append(button);
    for (const instance of entries.get(ref) || []) {
      const save = el('button', 'save-citation', pageLabel(instance) + ' · 存笔记');
      save.prepend(icon('bookmark'));
      save.title = '保存结论和原文 · ' + instance.claim;
      save.setAttribute('aria-label', save.title);
      save.onclick = action(() => openReference(ref, instance, turn.id));
      card.append(save);
    }
    references.append(card);
  }
  return references;
}

export function renderAnswer(turn, openReference) {
  const result = turn.result;
  const fragment = document.createDocumentFragment();
  const answer = el('div', 'answer');
  answer.innerHTML = result.answer_html;
  const entries = new Map();
  for (const button of answer.querySelectorAll('[data-reference]')) {
    const ref = result.references.find(r => String(r.number) === button.dataset.reference);
    if (!ref) continue;
    const instance = result.citations?.find(c => String(c.id) === button.dataset.citation && c.number === ref.number);
    bindCitation(button, ref, instance, openReference);
    if (ref.has_original && instance?.precision === 'span') {
      if (!entries.has(ref)) entries.set(ref, []);
      entries.get(ref).push(instance);
    }
  }
  if (result.coverage_warning) answer.prepend(el('p', 'coverage-warning', result.coverage_warning));
  fragment.append(answer, copyActions(answer, result.references, result.citations));
  if (result.references.length) fragment.append(bibliography(turn, openReference, entries));
  else if (paperScope()?.length || result.trace?.stages?.some(s => s.details?.some(d => d.label === '尚缺证据' || d.label === '对比目标'))) {
    fragment.append(compareButton(turn, openReference));
  }
  return fragment;
}
