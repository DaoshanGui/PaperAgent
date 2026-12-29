import {$, el, api, notify} from './ui.js';

export function run(fn) {
  return async event => {
    event?.preventDefault();
    const target = event?.currentTarget;
    if (target?.tagName === 'BUTTON') target.disabled = true;
    try { return await fn(event); }
    catch (error) {
      const dialog = document.querySelector('dialog[open].panel');
      if (!dialog) return notify(error.message);
      let box = dialog.querySelector('[role=alert]');
      if (!box) { box = el('p'); box.setAttribute('role','alert'); dialog.prepend(box); }
      box.textContent = error.message;
      box.scrollIntoView({block:'nearest'});
    } finally { if (target) target.disabled = false; }
  };
}
export function button(label, fn, style = 'secondary') {
  const node = el('button', style, label);
  node.type = 'button';
  node.onclick = run(fn);
  return node;
}
export function row(...children) {
  const node = el('div','actions');
  node.append(...children);
  return node;
}
export function section(...children) {
  const node = el('div','stack surface');
  node.append(...children);
  return node;
}
export function field(parent, name, value = '', options, type = 'text') {
  const label = el('label','',name);
  const input = el(options ? 'select' : type === 'textarea' ? 'textarea' : 'input');
  if (options) for (const item of options) {
    const [key,text] = Array.isArray(item) ? item : [item,item];
    input.add(new Option(text,key));
  } else if (type !== 'textarea') input.type = type;
  input.value = value;
  label.append(input);
  parent.append(label);
  return input;
}
export function panel(id, title, wide = false, back) {
  let modal = $(id);
  if (!modal) {
    modal = el('dialog');
    modal.id = id;
    document.body.append(modal);
  }
  modal.className = 'panel' + (wide ? ' wide' : '');
  modal.setAttribute('aria-label',title);
  modal.replaceChildren(row(el('h2','',title),button('关闭',()=>modal.close(),'text-link')));
  if (back) modal.append(button('← 返回',back,'text-link'));
  if (!modal.open) modal.showModal();
  modal.scrollTop = 0;
  return modal;
}
export const send = (url, object, method='POST') => api(url,{method,body:JSON.stringify(object)});
