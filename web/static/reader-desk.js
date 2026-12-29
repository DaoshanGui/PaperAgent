import {$, el, api, notify} from './ui.js';
import {state} from './state.js';
import {button, field, run, row, panel, section, send} from './panels.js';

const url = paper => '/api/papers/' + encodeURIComponent(paper.id);
const imageUrl = (paper, n, version) => url(paper) + '/pages/' + n + '.png?version=' + encodeURIComponent(version);
const percent = unit => unit * 100 + '%';

function overlay(sheet, box) {
  const rect = el('div','figure-rect');
  Object.assign(rect.style,{left:percent(box.x),top:percent(box.y),width:percent(box.width),height:percent(box.height)});
  sheet.append(rect);
  return rect;
}

export function readerDesk({openPaper, expand, current}) {
  const tabs = new Map(), content = $('reader-content'), side = $('companion');
  let active, drawing, region, sideController;
  function renderTabs() {
    const strip = $('reader-tabs');
    strip.hidden = tabs.size < 2;
    strip.replaceChildren(...Array.from(tabs.values()).map(({paper,resume}) => {
      const node = button(paper.title, () => openPaper(paper,{resume,deferHints:true}),'reader-tab');
      node.setAttribute('aria-pressed', String(paper.id === active?.paper.id));
      node.title = paper.title;
      if (paper.id === active?.paper.id) return node;
      const group = el('span');
      const close = button('×',()=>{tabs.delete(paper.id);renderTabs();},'');
      close.setAttribute('aria-label','移除标签 '+paper.title);
      group.append(node,close);
      return group;
    }));
  }
  function mark(value) {
    drawing = value;
    content.classList.toggle('drawing',value);
    $('draw-figure').setAttribute('aria-pressed',String(value));
    if (value) notify('拖动框选图表，再填写笔记。');
    else notify('');
  }
  function closePair() {
    sideController?.abort();
    side.hidden = true;
    side.replaceChildren();
    $('pair').textContent = '并排';
  }
  function release() {
    if (active) active.resume.page = current();
    active = null;
    $('page-tools').hidden = $('reader-tabs').hidden = true;
    if (drawing) mark(false);
    closePair();
    region?.remove();
    content.scrollLeft = 0;
  }
  function attach(paper, data, view, signal) {
    const version = data.document_version;
    active = {paper,resume:{page:current(),version}};
    tabs.set(paper.id,active);
    renderTabs();
    if (!view) return;
    const target = $('page-go'), count = data.page_count;
    const toc = $('toc');
    $('page-tools').hidden = false;
    target.max = count;
    target.value = current();
    $('page-total').textContent = '/ '+count+' 页';
    content.addEventListener('scroll',()=>{
      if (document.activeElement !== target) target.value = current();
    },{signal,passive:true});
    $('page-jump').onclick = run(async ()=>{
      if (!target.value || !target.reportValidity()) return;
      await view.jump(target.valueAsNumber);
    });
    target.onkeydown = e=>{ if (e.key==='Enter') { e.preventDefault(); $('page-jump').click(); } };
    $('page-scale').value = '';
    $('page-scale').onchange = e=>view.scale(e.target.value);
    toc.hidden = !data.outline?.length;
    toc.replaceChildren(new Option('目录',''),...(data.outline || []).map(item=>
      new Option('　'.repeat(Math.min(6,Math.max(0,item.level-1)))+item.title,item.page)));
    toc.onchange=run(async ()=>{ if (toc.value) await view.jump(Number(toc.value)); toc.value=''; });
    $('pair').onclick=run(()=>side.hidden ? pair(paper) : closePair());
    const endpoint = url(paper)+'/figures';
    $('figures').onclick=run(async function show() {
      const items = await api(endpoint,{signal});
      if (signal.aborted) return;
      const modal = panel('regions','图表笔记');
      if (!items.length) modal.append(el('p','','点击“框选图表”，在 PDF 中拖动选择区域。'));
      for (const item of items) {
        const jump = button('第 '+item.page+' 页 · 定位',async ()=>{
          modal.close();
          await view.jump(item.page);
          if (signal.aborted) return;
          region?.remove();
          const sheet = $('source-page-'+item.page)?.querySelector('.pdf-sheet');
          if (sheet) {
            region = overlay(sheet,item);
            region.scrollIntoView({block:'center',inline:'center'});
          }
        });
        if (item.version !== version) { jump.disabled = true; jump.textContent = '原文已换版'; }
        modal.append(section(el('span','',item.caption),row(jump,button('删除',async ()=>{
          if (!confirm('删除这条图表笔记？')) return;
          await api(endpoint+'/'+item.id,{method:'DELETE'});
          region?.remove();
          await show();
        }))));
      }
    });
    $('draw-figure').onclick=()=>mark(!drawing);
    content.addEventListener('pointerdown',event=>{
      const sheet = event.target.closest('.pdf-sheet');
      if (!drawing || !sheet || !event.isPrimary || event.button!==0) return;
      event.preventDefault();
      sheet.setPointerCapture(event.pointerId);
      const clamp = value=>Math.min(1,Math.max(0,value));
      function point(e) {
        const r=sheet.getBoundingClientRect();
        return [clamp((e.clientX-r.left)/r.width),clamp((e.clientY-r.top)/r.height)];
      }
      const [x,y]=point(event);
      const update=e=>{
        const [endX,endY] = point(e);
        const box={x:Math.min(x,endX), y:Math.min(y,endY),width:Math.abs(x-endX),height:Math.abs(y-endY)};
        region?.remove();
        region=overlay(sheet,box);
        return box;
      };
      function end() { sheet.onpointermove = sheet.onpointerup = sheet.onpointercancel = null; }
      sheet.onpointermove=update;
      sheet.onpointercancel=()=>{end();region?.remove();mark(false);};
      sheet.onpointerup=e=>{
        end();
        mark(false);
        const box=update(e);
        if (box.width < .005 || box.height < .005) { region.remove(); return; }
        const page=Number(sheet.closest('.source-page').dataset.page);
        const modal=panel('region-edit','第 '+page+' 页 · 图表笔记');
        const caption=field(modal,'记录图表内容或你的解读','',null,'textarea');
        caption.focus();
        modal.append(button('保存图表笔记',async ()=>{
          if (!caption.value.trim()) throw new Error('请填写笔记内容。');
          await send(endpoint,{...box,version,page,caption:caption.value});
          modal.close();
          notify('图表笔记已保存。');
        },'primary'));
      };
    },{signal});
  }

  function pair(paper) {
    const list = state.papers.filter(p=>p.has_original && p.format==='pdf');
    if (!list.length) return;
    expand(true);
    side.hidden = false;
    $('pair').textContent = '结束并排';
    const controls = row();
    const other = field(controls,'',list.find(p=>p.id!==paper.id)?.id || paper.id,list.map(p=>[p.id,p.title]));
    other.setAttribute('aria-label','对照论文');
    const page = field(controls,'页码','1',null,'number');
    page.min=1;
    const img = el('img'), status=el('small');
    function show() {
      if (page.value && page.reportValidity() && img.dataset.version) {
        img.src=imageUrl({id:other.value},page.value,img.dataset.version);
        status.textContent = '共 '+page.max+' 页';
      }
    }
    img.onerror=()=>{status.textContent='页面加载失败，请重新打开。';};
    controls.append(button('前页',()=>{page.stepDown();show();}),button('后页',()=>{page.stepUp();show();}),status);
    side.append(controls,img);
    page.onchange=show;
    other.onchange=run(async ()=>{
      sideController?.abort();
      const {signal} = sideController = new AbortController();
      img.removeAttribute('src');
      delete img.dataset.version;
      const data = await api(url({id:other.value})+'/reader/manifest',{signal}).catch(e=>{if (!signal.aborted) throw e;});
      if (signal.aborted) return;
      page.value=1;
      page.max=data.page_count;
      img.dataset.version=data.document_version;
      show();
    });
    other.onchange();
  }
  return {attach,release};
}
