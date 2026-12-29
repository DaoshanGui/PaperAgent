import {$, api, el, download} from './ui.js';
import {state} from './state.js';
import {section, row, field, panel, button, send} from './panels.js';

export async function showMatrix(id, back, openPaper, chat, onlyMissing=false) {
  const url='/api/projects/'+id+'/matrix';
  const data=await api(url);
  const modal=panel('projects','证据矩阵 · '+data.title,true,back);
  modal.classList.add('matrix');
  const refresh = () => showMatrix(id,back,openPaper,chat,onlyMissing);
  async function commit(operation,dimension,values={}) {
    await send(url,{operation,dimension,revision:data.revision,project_revision:data.project_revision,...values},'PUT');
    await refresh();
  }
  const bar = row(button('添加维度',async ()=>{
    const name=prompt('新维度名称');
    if (name?.trim()) await commit('add',name.trim());
  }),button(onlyMissing?'全部单元格':'只看缺口',()=>{
    onlyMissing=!onlyMissing; return refresh();
  }));
  for (const fmt of ['xlsx','csv','md']) bar.append(button('导出 '+({xlsx:'Excel',csv:'CSV',md:'Markdown'})[fmt],
    ()=>download(url+'/export/'+fmt,{},'PaperAgent-matrix.'+fmt)));
  modal.append(bar,el('p','','点击单元格，选择项目会话中的引用或已关联的笔记。单独填写个人判断仍会保留缺口。'));
  const wrap = el('div','matrix-wrap'), table=el('table'), header=table.createTHead().insertRow();
  header.append(el('th','','论文 / 维度'));
  for (const dim of data.dimensions) {
    const th=el('th');
    th.append(button(dim,()=>{
      const name=prompt('修改维度名称',dim);
      if (name?.trim() && name!==dim) return commit('rename',dim,{name:name.trim()});
    },'text-link'));
    const del=button('×',()=>{
      if (confirm('移除「'+dim+'」和这一列的个人判断与证据关联？')) return commit('remove',dim);
    },'');
    del.setAttribute('aria-label','移除维度 '+dim);
    th.append(del);
    header.append(th);
  }
  let missing=0;
  const body=table.createTBody();
  for (const p of data.papers) {
    const tr=body.insertRow();
    tr.append(el('th','',p.title));
    for (const dim of data.dimensions) {
      const cell=data.cells[p.id][dim] || {memo:'',sources:[]};
      const td=tr.insertCell();
      const items=cell.sources.map(key=>data.sources[key]);
      const unresolved=cell.stale || !items.length || items.every(i=>i.kind==='待核验引用');
      if (unresolved) missing++;
      if (onlyMissing && !unresolved) continue;
      const label=cell.stale?'来源已变化':!items.length?'尚缺证据':unresolved?'待核验':items.length+' 项来源';
      const node=button(label,()=>edit(p,dim,cell),'matrix-cell');
      node.classList.toggle('gap',unresolved);
      node.append(el('span','',cell.memo || items[0]?.claim || '补充材料'));
      td.append(node);
    }
  }
  if (!data.papers.length) modal.append(el('p','','请先为项目关联论文。'));
  else { modal.append(el('strong','','需核对或补充 '+missing+' 格'),wrap); wrap.append(table); }

  function edit(p,dim,cell) {
    const chosen=new Set(cell.sources);
    const modal=panel('projects',dim,true,refresh);
    modal.append(el('h3','',p.title));
    const memo=field(modal,'个人判断',cell.memo,null,'textarea');
    modal.append(button('保存单元格',()=>commit('write',dim,{paper:p.id,memo:memo.value,sources:[...chosen]}),'primary'));
    if (cell.stale) modal.append(el('p','','原来源已失效，保存时将移除失效关联。'));
    const sources=Object.values(data.sources).filter(item=>item.paper===p.id);
    if (!sources.length) modal.append(el('p','','当前论文没有可定位的材料，请先为项目关联会话或笔记。'));
    for (const source of sources) {
      const check=el('input'), label=el('label');
      check.type='checkbox'; check.checked=chosen.has(source.id);
      check.onchange=()=>check.checked?chosen.add(source.id):chosen.delete(source.id);
      label.append(check,' '+source.kind+' · '+source.claim);
      const item=section(label);
      if (source.question) item.append(el('small','',source.question));
      for (const piece of source.excerpts) item.append(el('blockquote','','第 '+piece.page+' 页 · '+piece.quote));
      const links=row(button('查看原文',async ()=>{
        const paper=state.papers.find(r=>r.id===p.id);
        if (!paper) throw new Error('原文未找到。');
        modal.close();
        await openPaper(paper,{locations:source.locations,instance:{document_version:source.version},
          resume:source.page?{version:source.version,page:source.page}:null});
        if (source.region && !$('figures').hidden) $('figures').click();
      }));
      if (source.job) links.append(button('查看回答',()=>{modal.close();return chat.selectSession(source.session,source.job);}));
      item.append(links);
      modal.append(item);
    }
  }
}
