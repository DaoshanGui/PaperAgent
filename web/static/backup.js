import {$, api, el} from './ui.js';
import {button, panel, row, run, section, send} from './panels.js';

export function backupCenter(dismiss) {
  async function open() {
    dismiss();
    const base='/api/backups';
    const data = await api(base);
    const modal = panel('backups','数据与备份',true);
    const result=el('output');
    const automatic=el('input');
    automatic.type='checkbox';
    automatic.checked=data.automatic;
    automatic.onchange=run(async ()=>{
      try { await send(base+'/auto?enabled='+automatic.checked,{},'PUT'); }
      catch(error) { automatic.checked = !automatic.checked; throw error; }
    });
    const label=el('label');
    label.append(automatic,' 每日自动备份 · 保留最近 7 份自动备份');
    const report=info=>'检查了 '+info.sessions+' 个会话、'+info.originals+' 份原文、'+info.notes+
      ' 条文字笔记和 '+info.projects+' 个项目。'+(info.issues.length?
        '发现 '+info.issues.length+' 项异常 · '+info.issues.slice(0,10).join('、'):'检查通过。');
    modal.append(label,el('p','','备份包含原文、会话、档案和笔记等本地资料，请妥善保管。恢复会新建工作区，进入后需更新检索索引。'),
      row(button('检查完整性',async ()=>{
        result.textContent='正在核对数据和原文…';
        result.textContent=report(await send(base+'/check',{}));
      }),button('立即备份',async ()=>{
        result.textContent='正在备份…';
        await send(base,{});
        await open();
      },'primary')),result);
    if (data.failed) modal.append(el('p','','上次自动备份失败，请检查磁盘和原文。'));
    for (const file of data.items) {
      const url=base+'/'+file.name;
      const link=el('a','text-link','下载');
      link.href=url;link.download=file.name;
      const day=file.name.match(/(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})/);
      const title=(file.name.startsWith('auto')?'自动':'手动')+' · '+day.slice(1,4).join('-')+' '+day.slice(4).join(':');
      modal.append(section(row(el('strong','',title),el('small','',(file.bytes/1048576).toFixed(2)+' MB'),link,
        button('恢复到新目录',async ()=>{
          if (!confirm('将在数据目录旁创建独立工作区，当前工作区保持不变。')) return;
          const out=await send(url+'/restore',{});
          result.textContent=report(out.report)+' 新工作区位于 '+out.directory+
            '。启动时用 --data-dir 指定此目录。';
          result.scrollIntoView({block:'nearest'});
        }))));
    }
    if (!data.items.length) modal.append(el('p','','还没有备份。'));
  }
  $('show-backups').onclick=run(open);
}
