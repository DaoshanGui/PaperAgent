import {$, el} from './ui.js';
import {read, write, workspaceKey} from './state.js';
import {button, field, row, panel} from './panels.js';

const defaults = {theme:'auto', width:48, prompts:true, resume:true, reading:true, notes:true, text:'normal'};
const shortcuts = [['Ctrl / ⌘ + K','搜索'],['1','工作台'],['2','论文库'],['3','笔记中心'],
  ['4','研究项目'],['5','用量与预算'],['/','聚焦问题'],['?','外观与快捷键'],['Esc','关闭浮层或阅读器']];

export function appearance(dismiss) {
  const key = workspaceKey('appearance'), root=document.documentElement;
  const system = window.matchMedia('(prefers-color-scheme:dark)');
  let prefs;
  try { prefs = {...defaults,...JSON.parse(read(key) || '{}')}; }
  catch { prefs={...defaults}; }
  const handle=$('reader-divider');
  function layout(value) {
    const minimum=Math.max(32, Math.ceil(34400/innerWidth));
    const rail=$('sidebar');
    const occupied=rail.classList.contains('drawer') ? 0 : rail.offsetWidth;
    const maximum=Math.max(minimum, Math.min(66, Math.floor(100-(380+occupied)*100/innerWidth)));
    const width=Math.max(minimum,Math.min(maximum,value));
    root.style.setProperty('--reader-width',width+'vw');
    handle.setAttribute('aria-valuenow',width);
    handle.setAttribute('aria-valuetext','阅读区占 '+width+'%');
    handle.setAttribute('aria-valuemin',minimum);
    handle.setAttribute('aria-valuemax',maximum);
    return width;
  }
  function apply() {
    root.dataset.theme=prefs.theme==='auto' ? (system.matches?'dark':'light') : prefs.theme;
    root.classList.toggle('large-text',prefs.text==='large');
    for (const name of ['prompts','resume','reading','notes']) root.classList.toggle('hide-'+name,!prefs[name]);
    layout(Number.isFinite(prefs.width)?prefs.width:48);
  }
  function save() { apply(); write(key,JSON.stringify(prefs)); }
  apply();
  system.addEventListener('change',apply);
  window.addEventListener('resize',apply);
  new ResizeObserver(apply).observe($('sidebar'));
  function settings() {
    dismiss();
    const modal=panel('preferences','外观与快捷键');
    const theme=field(modal,'主题',prefs.theme,[['auto','跟随系统'],['light','浅色'],['dark','深色']]);
    const text=field(modal,'回答字号',prefs.text,[['normal','标准'],['large','大号']]);
    theme.onchange=()=>{prefs.theme=theme.value;save();};
    text.onchange=()=>{prefs.text=text.value;save();};
    modal.append(el('strong','','首页显示'));
    const choices=el('div','preference-options');
    for (const [key,value] of Object.entries({prompts:'示例问题',resume:'上次会话',reading:'最近阅读',notes:'最近笔记'})) {
      const label=el('label'), node=el('input');
      node.type='checkbox';
      node.checked=!!prefs[key];
      node.onchange=()=>{prefs[key]=node.checked;save();};
      label.append(node,value);
      choices.append(label);
    }
    const help=el('div','shortcut-grid');
    for (const [code,label] of shortcuts) help.append(row(el('kbd','',code),el('span','',label)));
    modal.append(choices,el('strong','','快捷键'),help,el('small','','输入时保留常规按键。桌面端拖动阅读区左边缘调整宽度，也可聚焦分隔条后使用方向键，双击恢复默认。'),
      row(button('恢复默认',()=>{prefs={...defaults};save();settings();}),button('完成',()=>modal.close(),'primary')));
  }
  $('show-preferences').onclick=settings;
  document.addEventListener('keydown',event=>{
    if (event.defaultPrevented || event.isComposing || event.repeat || event.metaKey || event.ctrlKey ||
        event.altKey || document.querySelector('dialog[open]') || event.target.isContentEditable ||
        event.target.closest('textarea,input,select') || !$('reader').hidden) return;
    const target={'1':'show-chat','2':'show-library','3':'show-notes','4':'show-projects','5':'show-usage','?':'show-preferences'}[event.key];
    if (target) { event.preventDefault(); $(target).click(); }
    if (event.key==='/' && $('question').offsetParent && !$('question').disabled) {
      event.preventDefault(); dismiss(); $('question').focus();
    }
  });
  handle.onpointerdown=e=>{
    if (e.button!==0 || !e.isPrimary) return;
    handle.setPointerCapture(e.pointerId);
    handle.classList.add('dragging');
  };
  handle.onpointermove=e=>{
    if (handle.hasPointerCapture(e.pointerId)) prefs.width=layout(Math.round(100*(innerWidth-e.clientX)/innerWidth));
  };
  handle.onlostpointercapture=()=>{handle.classList.remove('dragging');save();};
  handle.ondblclick=()=>{prefs.width=48;save();};
  handle.onkeydown=e=>{
    if (!['ArrowLeft','ArrowRight','Home','End'].includes(e.key)) return;
    e.preventDefault();
    const width=Number(handle.getAttribute('aria-valuenow'));
    prefs.width=layout(({ArrowLeft:width+2,ArrowRight:width-2,Home:0,End:100})[e.key]);
    save();
  };
}
