import {$, api, el, notify} from './ui.js';
import {button, field, panel, row, run, section, send} from './panels.js';

function count(data) {
  const amount = Number(data.cost);
  return section(el('strong','',data.calls+' 次请求 · 其中阅读关联 '+data.reading+' 次'),
    el('span','','输入 '+data.input.toLocaleString()+' · 输出 '+data.output.toLocaleString()+' Token'),
    el('span','',data.calls===data.unpriced?'暂无可计费用量':'已计价部分约 ¥'+amount.toLocaleString('zh-CN',{maximumFractionDigits:8})),
    el('small','','失败 '+data.failed+' 次 · 未返回用量 '+data.missing+' 次 · 未计价 '+data.unpriced+' 次'),
    el('small','',data.reserved_tokens?'另预留 '+data.reserved_tokens+' Token · ¥'+Number(data.reserved_cost).toFixed(6):''));
}

export function displayMode(mode) {
  $('show-usage').querySelector('span').textContent = ({economy:'节省',local:'仅本地',deep:'深入'})[mode] || '';
}

export function usageCenter(dismiss) {
  async function open(project='') {
    dismiss();
    const [data,projects]=await Promise.all([api('/api/usage'+(project?'?project='+project:'')),api('/api/projects')]);
    const modal=panel('usage-center','用量与预算',true);
    const grid=el('div','project-grid');
    const summary=el('div'), form=el('div');
    modal.append(grid);
    grid.append(summary,form);
    summary.append(el('h3','','今日 · 全工作区'),count(data.today));
    const scope=field(summary,'累计范围',project,[['','全部记录'],...projects.map(p=>[p.id,p.title])]);
    scope.onchange=run(()=>open(scope.value));
    summary.append(count(data.total));
    const details=el('details','resource-list');
    details.append(el('summary','','按日期、模型和阶段查看'));
    for (const group of data.groups) details.append(section(
      el('strong','',[group.day,group.model,group.stage].join(' · ')),
      el('span','',group.calls+' 次 · '+group.input+' 输入 · '+group.output+' 输出'),
      el('small','','未返回用量 '+group.missing+' 次 · 未计价 '+group.unpriced+' 次')));
    summary.append(details);
    const p=data.policy;
    form.append(el('h3','','模型设置 · '+data.model));
    const mode=field(form,'工作模式',p.mode,[['standard','标准 · 沿用项目配置'],['local','仅本地 · 禁止模型请求'],
      ['economy','节省 · 限制上下文、输出和请求数'],['deep','深入 · 启用分步取证']]);
    const inputs={};
    for (const [key,label] of Object.entries({daily_calls:'每日请求上限',daily_tokens:'每日 Token 预算',
      input_rate:'输入单价（元 / 百万 Token）',output_rate:'输出单价（元 / 百万 Token）',daily_cny:'每日费用预算（元）'})) {
      const node=field(form,label,p[key],null,'number');
      node.min=0;node.step=['daily_calls','daily_tokens'].includes(key)?1:'0.000001';
      inputs[key]=node;
    }
    form.append(el('small','','上限为 0 表示不限。按本机日期结算，单价仅作用于后续请求。Token 和费用按输入及最大输出预留，未返回用量时保留预留值。账单以供应商为准。'),
      row(button('保存用量设置',async ()=>{
        const settings={revision:p.revision,mode:mode.value};
        for (const [key,node] of Object.entries(inputs)) {
          if (!node.reportValidity()) return;
          settings[key]=Number(node.value);
        }
        if (settings.daily_cny && (!settings.input_rate || !settings.output_rate)) throw new Error('请先填写两项单价。');
        await send('/api/usage',settings,'PUT');
        displayMode(settings.mode);
        modal.close();
        notify('已保存用量设置。');
      },'primary')));
  }
  $('show-usage').onclick=run(()=>open());
}
