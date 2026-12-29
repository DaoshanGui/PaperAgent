import {el, notify} from './ui.js';

// The track owns the scroll height. Only visible pages and one neighbour on
// either side own a text layer, image, or in-flight layout request.
export function pdfViewport(content, pages, load, render) {
  const track = el('div', 'pdf-track');
  content.replaceChildren(track);
  const slots = new Map();
  let tops = [], frame = 0, closed = false, width = 0;
  const last = pages.length - 1;

  function pageAt(y) {
    let lo = 0, hi = last;
    while (lo < hi) {
      const mid = Math.ceil((lo + hi) / 2);
      if (tops[mid] <= y) lo = mid;
      else hi = mid - 1;
    }
    return lo;
  }

  function remove(i, slot) {
    slot.controller.abort();
    slot.node.remove();
    slots.delete(i);
  }
  function mount(i) {
    const node = el('div', 'pdf-slot');
    const slot = {node, controller: new AbortController()};
    slots.set(i, slot);
    node.dataset.index = i;
    node.style.top = tops[i] + 'px';
    // Maintain document order for cross-page selections, even on reverse scroll.
    const next = [...track.children].find(child => Number(child.dataset.index) > i);
    track.insertBefore(node, next || null);
    slot.ready = load(i + 1, slot.controller.signal).then(page => {
      if (slots.get(i) !== slot) return;
      slot.page = page;
      node.append(render(page));
      return page;
    }).catch(error => {
      if (slot.controller.signal.aborted) return;
      const retry = el('button', 'secondary', '重新加载第 ' + (i + 1) + ' 页');
      retry.onclick = () => { remove(i, slot); update(); };
      node.append(retry);
      notify(error.message);
    });
  }
  function update() {
    if (closed) return;
    const low = Math.max(0, pageAt(content.scrollTop) - 1);
    const high = Math.min(last, pageAt(content.scrollTop + content.clientHeight) + 1);
    for (const [i, slot] of slots) {
      if (i < low || i > high) remove(i, slot);
    }
    for (let i = low; i <= high; i++) {
      if (!slots.has(i)) mount(i);
    }
  }
  function resize(initial = 0) {
    if (closed || !track.clientWidth) return;
    if (width !== track.clientWidth) {
      const y = content.scrollTop;
      const current = width ? pageAt(y) : initial;
      const fraction = width ? (y - tops[current]) / (tops[current + 1] - tops[current]) : 0;
      width = track.clientWidth;
      // .source-page has 8px padding + 1px border per edge, 24px label and 18px gap.
      tops = [0];
      for (const page of pages) tops.push(tops.at(-1) + 60 + (width - 18) * page.height / page.width);
      track.style.height = tops.at(-1) + 'px';
      for (const [i, slot] of slots) slot.node.style.top = tops[i] + 'px';
      content.scrollTop = tops[current] + fraction * (tops[current + 1] - tops[current]);
    }
    update();
  }
  function schedule() {
    if (!frame) frame = requestAnimationFrame(() => { frame = 0; update(); });
  }
  const observer = new ResizeObserver(() => resize());
  observer.observe(content);
  observer.observe(track);
  content.addEventListener('scroll', schedule, {passive: true});

  async function jump(number) {
    const i = number - 1;
    if (closed || !pages[i]) return;
    if (!tops.length) resize(i);
    content.scrollTop = tops[i];
    update();
    const slot = slots.get(i);
    if (!slot || !await slot.ready || slots.get(i) !== slot) return;
    slot.node.querySelector('mark')?.scrollIntoView({block: 'center', behavior: 'instant'});
  }
  function close() {
    closed = true;
    observer.disconnect();
    content.removeEventListener('scroll', schedule);
    cancelAnimationFrame(frame);
    for (const [i, slot] of slots) remove(i, slot);
  }
  return {
    scale: value => { track.style.width = value; resize(); },
    jump, close,
    current: () => tops.length ? pageAt(content.scrollTop + content.clientHeight * .3) + 1 : 1,
    page: number => slots.get(number - 1)?.ready,
    visible: () => [...slots.values()].map(s => s.page).filter(Boolean).sort((a,b) => a.page - b.page)
  };
}
