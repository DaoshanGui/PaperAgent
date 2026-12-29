import {el} from './ui.js';

export function searchPattern(query) {
  const words = query.split(/\s+/).filter(Boolean).map(s => s.replace(/[.*+?^$()|[\]\\]/g, '\\$&'));
  return words.length ? new RegExp('(' + words.join('|') + ')', 'iu') : null;
}

export function highlight(node, text, pattern) {
  if (!pattern) node.textContent = text;
  else text.split(pattern).forEach((part, i) => node.append(i % 2 ? el('mark', '', part) : part));
}
