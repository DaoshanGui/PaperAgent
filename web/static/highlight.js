import {el} from './ui.js';

export const fold = text => text.normalize('NFKC').toLowerCase().replace(/ß/g, 'ss').replace(/ς/g, 'σ');
export function searchPattern(query) {
  const words = fold(query).split(/\s+/).filter(Boolean).map(s => s.replace(/[.*+?^$()|[\]\\]/g, '\\$&'));
  return words.length ? new RegExp(words.sort((a,b) => b.length - a.length).join('|'), 'gu') : null;
}

const segmenter = Intl.Segmenter && new Intl.Segmenter(undefined, {granularity:'grapheme'});
export function highlight(node, text, pattern) {
  if (!pattern) { node.textContent = text; return; }
  let folded = '', cursor = 0;
  const offsets = [];
  for (const entry of segmenter ? segmenter.segment(text) : text) {
    const part = entry.segment || entry;
    const normalized = fold(part);
    for (let i = 0; i < normalized.length; i++) offsets.push([cursor, cursor + part.length]);
    folded += normalized;
    cursor += part.length;
  }
  cursor = 0;
  for (const match of folded.matchAll(pattern)) {
    const start = offsets[match.index][0], end = offsets[match.index + match[0].length - 1][1];
    if (start < cursor) continue;
    node.append(text.slice(cursor, start), el('mark','',text.slice(start,end)));
    cursor = end;
  }
  node.append(text.slice(cursor));
}
