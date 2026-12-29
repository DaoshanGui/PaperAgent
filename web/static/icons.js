// Shared outline icons. Titles and accessible names live on the host controls.
const strokes = {
  panel: 'M4 4h16q1 0 1 1v14q0 1-1 1H4q-1 0-1-1V5q0-1 1-1ZM9 4v16',
  star: 'm12 2 3.03 6.3 6.97.93-5.1 4.85L18.2 21 12 17.64 5.8 21l1.3-6.92L2 9.23l6.97-.93Z',
  download: 'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
  filter: 'M3 7h4m4 0h10M3 17h10m4 0h4M7 7a2 2 0 1 1 4 0 2 2 0 1 1-4 0Zm6 10a2 2 0 1 1 4 0 2 2 0 1 1-4 0Z',
  locate: 'M5 12a7 7 0 1 0 14 0 7 7 0 1 0-14 0ZM12 2v5m0 10v5M2 12h5m10 0h5M11 12a1 1 0 1 0 2 0 1 1 0 1 0-2 0Z',
  upload: 'M12 16V3m-5 5 5-5 5 5M4 15v5h16v-5',
  refresh: 'M20 10a8 8 0 0 0-14-4L3 9m0-5v5h5M4 14a8 8 0 0 0 14 4l3-3m0 5v-5h-5',
  plus: 'M5 12h14M12 5v14',
  close: 'm6 6 12 12M6 18 18 6',
  home: 'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  books: 'M3 4h5v16H3zM8 4h5v16H8zM14 5l4-1 4 15-4 1zM3 8h5M8 16h5',
  user: 'M16 8a4 4 0 1 1-8 0 4 4 0 1 1 8 0ZM4 21a8 7 0 0 1 16 0',
  search: 'M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 1 1 15 0ZM16 16l5 5',
  clock: 'M3 11a9 9 0 1 1 2 7M3 5v6h5M12 7v5l3 2',
  note: 'M19 13v6q0 2-2 2H5q-2 0-2-2V7q0-2 2-2h7M9 15l1-4 9-9 3 3-9 9Z',
  chat: 'M7 4h10a4 4 0 0 1 4 4v7a4 4 0 0 1-4 4h-7l-6 3 1-4q-2-1-2-4V8a4 4 0 0 1 4-4Z',
  model: 'M12 2 3 7v10l9 5 9-5V7L12 2ZM3 7l9 5 9-5M12 12v10M7.5 4.5l9 5',
  arrow: 'M4 12h16m-6-6 6 6-6 6',
  send: 'M12 20V4m-7 7 7-7 7 7',
  trash: 'M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7m4-7v7',
  chart: 'M4 20V9m5 11V4m6 16v-7m5 7V7',
  paper: 'M5 2h9l5 5v15H5ZM14 2v6h5M9 12h6m-6 4h4',
  bookmark: 'M6 3h12v18l-6-4-6 4Z',
  copy: 'M9 9h12v12H9zM15 5V3H3v12h2',
  code: 'm8 7-6 5 6 5m8-10 6 5-6 5m-3-13-2 16',
  compare: 'M9 5H3v14h6M15 5h6v14h-6M12 3v18'
};

export function icon(name) {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('aria-hidden', 'true');
  svg.setAttribute('class', 'icon');
  const path = document.createElementNS(ns, 'path');
  path.setAttribute('d', strokes[name]);
  svg.append(path);
  return svg;
}
