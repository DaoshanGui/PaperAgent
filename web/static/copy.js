import {el, action} from './ui.js';
import {icon} from './icons.js';

// Export the public, rendered answer, including restored turns from older sessions.
function markdown(node) {
  if (node.nodeType === Node.TEXT_NODE) return node.data;
  const body = () => [...node.childNodes].map(markdown).join('');
  const tag = node.tagName;
  if (/^H[1-6]$/.test(tag)) return '#'.repeat(Number(tag[1])) + ' ' + body() + '\n\n';
  switch (tag) {
    case 'P': return body() + '\n\n';
    case 'STRONG': return '**' + body() + '**';
    case 'EM': return '*' + body() + '*';
    case 'BR': return '  \n';
    case 'HR': return '\n---\n';
    case 'A': return '[' + body() + '](' + node.getAttribute('href') + ')';
    case 'BLOCKQUOTE': return '> ' + body().trim().replaceAll('\n', '\n> ') + '\n\n';
    case 'OL':
    case 'UL': return [...node.children].map((child, i) =>
      ((node.start || 1) + i) + '. ' + markdown(child).trim().replaceAll('\n', '\n   ')
    ).join('\n') + '\n\n';
    case 'PRE': {
      const lang = node.firstChild?.className?.replace(/^language-/, '') || '';
      const fence = '`'.repeat(Math.max(3, ...(node.textContent.match(/`+/g) || []).map(s => s.length + 1)));
      return fence + lang + '\n' + node.textContent.trimEnd() + '\n' + fence + '\n\n';
    }
    case 'CODE': return '`' + node.textContent + '`';
    case 'TABLE': {
      const lines = [...node.rows].map(row => '| ' + [...row.cells].map(
        cell => markdown(cell).trim().replaceAll('|', '\\|')
      ).join(' | ') + ' |');
      if (lines.length) lines.splice(1, 0, '|' + ' --- |'.repeat(node.rows[0].cells.length));
      return lines.join('\n') + '\n\n';
    }
    default: return body();
  }
}

export function copyActions(answer, refs, citations = []) {
  const actions = el('div', 'copy-actions');
  function add(symbol, label, content) {
    const button = el('button', '', label);
    button.prepend(icon(symbol));
    let timer;
    button.onclick = action(async () => {
      try { await navigator.clipboard.writeText(content()); }
      catch { throw new Error('无法写入剪贴板，请允许浏览器复制或手动选择文本。'); }
      button.lastChild.textContent = '已复制';
      clearTimeout(timer);
      timer = setTimeout(() => { button.lastChild.textContent = label; }, 1600);
    });
    actions.append(button);
  }
  add('copy', '复制回答', () => answer.innerText.trim());
  function sources() {
    return refs.map(r => {
      const pages = citations.filter(c => c.number === r.number).flatMap(c => c.locations?.map(l => l.page) || []);
      const label = pages.length ? ' · 第 ' + [...new Set(pages)].join('、') + ' 页' : '';
      return `[${r.number}] ${r.title}${label}${r.source ? ' ' + r.source : ''}`;
    });
  }
  if (refs.length) add('books', '复制含出处', () => answer.innerText.trim() + '\n\n参考文献\n' + sources().join('\n'));
  add('code', '复制 Markdown', () =>
    markdown(answer).trim() + (refs.length ? '\n\n## 参考文献\n\n' + sources().join('\n\n') : ''));
  return actions;
}
