import {showMatrix} from './matrix.js';
import {$, api, el} from './ui.js';
import {state} from './state.js';
import {button, field, run, panel, row, section, send} from './panels.js';

const base = '/api/projects';
const kinds = {papers:'论文',sessions:'会话',notes:'笔记',figures:'图表笔记'};
function selector(modal, name, list, selected, names) {
  const group = el('details','resource-list');
  const header = el('summary');
  const update = () => header.textContent = kinds[name]+' · 已选 '+selected.size;
  group.append(header);
  const search = field(group,'搜索'+kinds[name]);
  const items = el('div','resource-items');
  group.append(items);
  modal.append(group);
  function draw() {
    const term = search.value.trim().toLowerCase();
    items.replaceChildren();
    let shown = 0;
    for (const item of list) {
      const title = [item.removed?'回收站':'',names.get(item.paper_id),item.title].filter(Boolean).join(' · ');
      if (term && !title.toLowerCase().includes(term)) continue;
      if (++shown > 100 && !selected.has(item.id)) continue;
      const check = el('input');
      check.type='checkbox';
      check.checked=selected.has(item.id);
      check.disabled=!!item.removed && !check.checked;
      check.onchange=()=>{
        if (check.checked) selected.add(item.id); else selected.delete(item.id);
        update();
      };
      const label = el('label');
      label.append(check,' '+title);
      items.append(label);
    }
    if (!shown) items.append(el('p','','没有匹配内容'));
    if (shown>100) items.append(el('small','','结果较多，请输入关键词缩小范围。'));
  }
  update();
  search.oninput=draw;
  group.ontoggle=()=>{if (group.open) draw();};
}

export function projects({chat,openPaper,dismiss}) {
  async function list() {
    dismiss();
    const projects = await api(base);
    const modal = panel('projects','研究项目',true);
    modal.append(row(el('small','','按研究主题组织资料，保留每次问答的论文范围。'),button('新建项目',()=>edit(),'primary')));
    const cards = el('div','project-grid');
    modal.append(cards);
    for (const p of projects) {
      const done = p.tasks.filter(t=>t.done).length;
      const card = section(el('strong','',p.title),el('span','',p.goal),
        el('small','',p.papers.length+' 篇论文 · '+p.sessions.length+' 个会话 · '+
        (p.notes.length+p.figures.length)+' 条笔记 · 任务 '+done+'/'+p.tasks.length));
      card.append(row(button(p.archived?'已归档 · 查看':'打开项目',()=>detail(p.id)),button('编辑',()=>edit(p))));
      cards.append(card);
    }
  }

  async function edit(p={}) {
    const data = await api(base+'/resources');
    const names = new Map(data.papers.map(item=>[item.id,item.title]));
    const modal = panel('projects',p.id?'编辑项目':'新建项目',true,list);
    const title = field(modal,'项目名称',p.title), goal = field(modal,'研究目标',p.goal,null,'textarea');
    title.maxLength=120;
    const tasks = field(modal,'任务（每行一项）',(p.tasks || []).map(t=>t.text).join('\n'),null,'textarea');
    const status = field(modal,'状态',p.archived?'已归档':'进行中',['进行中','已归档']);
    const links={};
    for (const name of Object.keys(kinds)) {
      const ids = new Set(p[name] || []);
      links[name]=ids;
      selector(modal,name,data[name],ids,names);
    }
    modal.append(row(el('small','','移除关联不会删除资料。'),button('保存项目',async ()=>{
      if (!title.value.trim()) throw new Error('请填写项目名称。');
      const lines=tasks.value.split('\n').map(t=>t.trim()).filter(Boolean);
      const payload={title:title.value,goal:goal.value,archived:status.value==='已归档',revision:p.revision||0,
        tasks:lines.map(text=>({text,done:!!p.tasks?.find(t=>t.text===text)?.done}))};
      for (const [name,ids] of Object.entries(links)) payload[name]=[...ids];
      const saved = await send(base+(p.id?'/'+p.id:''),payload,p.id?'PUT':'POST');
      await detail(saved.id);
    },'primary')));
    title.focus();
  }

  async function detail(id) {
    const [items,data]=await Promise.all([api(base),api(base+'/resources')]);
    const p=items.find(item=>item.id===id);
    const modal=panel('projects',p.title,true,list);
    const actions=row(button('编辑项目',()=>edit(p)));
    actions.append(button('证据矩阵',()=>showMatrix(id,()=>detail(id),openPaper,chat)));
    if (!p.archived && p.papers.length) actions.append(button('在项目内提问',async ()=>{
      const session=await send(base+'/'+id+'/session?revision='+p.revision);
      modal.close();
      await chat.selectSession(session.id);
    },'primary'));
    modal.append(el('p','',p.goal),actions);
    const tasks=section(el('strong','','研究任务'));
    p.tasks.forEach((task,i)=>{
      const label=el('label'), check=el('input');
      check.type='checkbox'; check.checked=task.done;
      check.onchange=run(async ()=>{
        const {id,...body}=structuredClone(p);
        body.tasks[i].done=check.checked;
        try { await send(base+'/'+id,body,'PUT'); }
        finally { await detail(id); }
      });
      label.append(check,task.text);
      tasks.append(label);
    });
    if (p.tasks.length) modal.append(tasks);
    for (const name of Object.keys(kinds)) {
      const selected=new Set(p[name]);
      if (!selected.size) continue;
      const group=section(el('strong','',kinds[name]+' · '+selected.size));
      for (const item of data[name].filter(it=>selected.has(it.id))) {
        group.append(button((item.removed?'回收站 · ':'')+item.title,async ()=>{
          if (name==='sessions') { modal.close(); return chat.selectSession(item.id); }
          const paper=state.papers.find(r=>r.id===(item.paper_id || item.id));
          if (!paper) throw new Error('请先从论文库回收站恢复文档。');
          modal.close();
          await openPaper(paper,{noteId:name==='notes'?item.id:null,
            resume:name==='figures'?{page:item.page,version:item.version}:null});
        },'text-link'));
      }
      modal.append(group);
    }
  }
  $('show-projects').onclick=run(list);
}
