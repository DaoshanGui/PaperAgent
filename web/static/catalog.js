import {$, api, el, notify} from './ui.js';
import {button, row, panel, field, run, send} from './panels.js';

export function catalog(refresh) {
  const url = '/api/catalog';
  let view = '全部';
  async function edit(paper, back) {
    const modal = panel('catalog','编辑书目信息',false,back);
    const fields = {};
    const names = {title:'论文标题',authors:'作者（用分号分隔）',venue:'期刊或会议',published:'发表时间',
      doi:'DOI',series:'版本组（相同名称关联）',edition:'版本名称'};
    for (const [key,name] of Object.entries(names)) fields[key] = field(modal,name,paper[key]);
    const file = field(modal,'从 BibTeX 或 RIS 填入','','','file');
    file.accept = '.bib,.ris,.txt';
    const choices = el('div','stack');
    modal.append(choices);
    file.onchange = run(async () => {
      if (!file.files[0]) return;
      if (file.files[0].size > 1000000) throw new Error('文件请控制在 1 MB 以内。');
      const refs = await send(url+'/parse',{text:await file.files[0].text()});
      choices.replaceChildren(...refs.map(r=>button(r.title,()=>{
        for (const [k,v] of Object.entries(r)) if (v) fields[k].value = v;
        choices.replaceChildren();
      })));
    });
    modal.append(row(el('small','','修改书目后需更新索引。'),button('保存书目',async () => {
      if (!fields.title.value.trim()) throw new Error('请填写标题。');
      const data = Object.fromEntries(Object.entries(fields).map(([k,node])=>[k,node.value]));
      const saved = await send(url+'/'+paper.id,{...data,revision:paper.revision},'PUT');
      await refresh();
      if (saved.reindex) notify('书目已保存，请更新检索索引。');
      if (back) await back(); else modal.close();
    },'primary')));
  }
  async function show() {
    const papers = await api(url);
    const modal = panel('catalog','书目与版本',true);
    const selected = new Set();
    const query = field(modal,'查找标题、作者、DOI 或版本组');
    const filter = field(modal,'显示',view,['全部','未读','在读','已读','疑似重复','多版本','回收站']);
    const bar = row(), list = el('div','stack');
    modal.append(bar,list);
    const apply = async changes => {
      if (!selected.size) throw new Error('先勾选文献。');
      if (changes.removed && !confirm('移入回收站后将退出检索，原文和笔记保留。')) return;
      await send(url+'/batch',{ids:[...selected],...changes});
      await refresh();
      await show();
    };
    function draw() {
      selected.clear();
      view = filter.value;
      const trash = view === '回收站';
      const hits = papers.filter(p=>p.removed === trash &&
        (trash || view==='全部' || p.reading===view || (view==='疑似重复' && p.similar.length)
        || (view==='多版本' && p.versions.length>1)) &&
        [p.title,p.authors,p.doi,p.series,p.edition].join(' ').toLowerCase().includes(query.value.toLowerCase()));
      bar.replaceChildren(button('全选结果',()=>list.querySelectorAll('input').forEach(n=>{
        n.checked = true; selected.add(n.value);
      })),button(trash?'恢复':'移入回收站',()=>apply({removed:!trash})));
      if (!trash) bar.append(...['未读','在读','已读'].map(reading=>button(reading,()=>apply({reading}))),
        button('收藏',()=>apply({favorite:true})),button('改分类',()=>{
          const category = prompt('分类名称，留空可清除');
          if (category !== null) return apply({category});
        }));
      list.replaceChildren(...hits.map(p=>{
        const check = el('input'), label = el('label');
        check.type='checkbox'; check.value=p.id;
        check.onchange=()=>check.checked ? selected.add(p.id) : selected.delete(p.id);
        label.append(check,' '+p.title);
        const item = row(label,el('small','',[p.reading,p.series,p.edition,
          p.similar.length ? '疑似重复 '+p.similar.length+' 篇' : ''].filter(Boolean).join(' · ')));
        item.classList.add('surface');
        if (!trash) item.append(button('编辑',()=>edit(p,show)));
        return item;
      }));
      if (!hits.length) list.append(el('p','','这里还没有论文。'));
    }
    query.oninput = filter.onchange = draw;
    draw();
  }
  $('manage-catalog').onclick = run(show);
  return async id => edit((await api(url)).find(p=>p.id===id));
}
