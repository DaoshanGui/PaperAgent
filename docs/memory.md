# 会话记忆：结构、规则压缩与语义压缩

已完成三步：结构与事实写入、规则压缩与预算检查，以及使用现有模型 API 的语义压缩。

## 1. 存储结构

`state.research_memory` 使用 `schema_version: 2`，保存以下三部分。压缩模式、更新次数、压缩次数等配置和统计仍位于顶层。

| 字段 | 内容 | 更新方式 |
| --- | --- | --- |
| `active` | 当前论文 `papers`、实体 `entities`、约束 `constraints`、比较对象 `comparison_targets`、待解决问题 `unresolved_questions`、当前引用 `citations` | NLU 判断为 `new_search` 时清空旧任务焦点；追问时保留未提供的字段，有新值则替换 |
| `facts` | 通过回答证据审查的结论，包含完整文本和来源 | 新结论追加；相同文本和来源重复出现时更新最近轮次，并移至末尾 |
| `summary` | 较早事实的摘要，带原始事实、论文与段落来源 | 超预算时由模型生成，经校验后替换对应旧事实；旧摘要也可继续合并 |

例如，第 8 轮回答的事实记录可以是：

```json
{
  "id": "f-<由文本与来源计算的稳定标识>",
  "text": "A 的实验结论仅在条件 X 下成立 [paper-a/chunk-12]",
  "kind": "audited_claim",
  "source_chunk_ids": ["chunk-12"],
  "source_paper_ids": ["paper-a"],
  "created_turn": 8,
  "last_used_turn": 8
}
```

轮次从 1 开始。`last_used_turn` 表示该结论最近一次再次通过审查并被写入的轮次，不表示仅出现在提示词中。去重依据文本和来源的精确匹配，尚不合并语义相似的结论。

为兼容已有 Python 调用，`ResearchMemory` 内部暂时沿用 `confirmed_papers`、`verified_facts` 等属性名；`to_dict()`、`context()` 输出新结构，存档中不同时维护两套字段。

## 2. 一轮问答的数据流

```text
读取会话记忆（兼容旧版格式）
  → 将 active、facts、summary 交给 Guardrails / NLU
  → 检索与生成回答
  → Grounding 审查回答中的结论是否得到引用证据支持
  → Memory 更新当前任务，并保存通过审查的回答片段
  → 估算实际记忆上下文大小；超预算时执行规则去重
  → 若仍超预算，选择未受保护的较早事实及旧摘要
  → API 生成摘要 → 检查来源和大小 → API 独立审查含义及覆盖
  → 成功则原子替换选中历史；失败保留本轮更新后的原记忆
  → 写回 state.research_memory，供下一轮使用
```

Memory 复用已有 `grounding_validation.claims`，不会再调用模型抽取事实。只有整体审查通过、片段确实出现在回答中、支持标记为真，而且片段内全部引用都匹配本轮证据和引用列表，才写入 `facts`。拒答或澄清不新增事实。无模型的降级回答没有 Grounding 审查，也不写入新的事实。

`audited_claim` 表示经过模型证据审查，不代表绝对正确。NLU 的当前任务字段仍采用可追溯检查，不等同于已验证的论文结论。原始聊天消息的存储逻辑不变。

## 3. 旧会话与可查看结果

旧版 `verified_facts` 实际是证据段落前缀。迁移后保留其原文和可用来源，标记为 `kind: legacy_excerpt`，不将它升级为已审查结论，也不虚构历史轮次。旧任务字段恢复到 `active`，直到下一次新任务更新。

`/memory` 展示新结构；下一轮正常执行后，会话状态写回新格式。`/save`、`/load` 继续保存和恢复原始聊天与记忆。旧文件只有在读取记忆时转换，原文件不会被自动改写。

## 4. 规则压缩与预算检查（第二步）

预算只统计 `context()` 实际送入 Guardrails / NLU 的记忆 JSON，不统计存档中的轮次、事实 ID、更新次数和压缩诊断。`facts` 的正文、类型、论文及段落来源仍进入提示词。该预算不是整条提示词或整个会话的上下文上限。

当前估算方式为 ASCII 字符约 4 字符/token、非 ASCII 字符约 1 字符/token。这样避免把中文也简单除以 4；它仍是启发式估算，不是特定模型 tokenizer 的精确计数。诊断中的 `estimator` 明确记录此口径。

1. 默认预算仍为 `compression_token_threshold=512`。`compressed` 模式超预算才自动执行规则；`on` 不执行自动规则，`off` 不提供记忆上下文。
2. 规则删除重复的任务字段与重复事实。事实文本或来源不同就保留，不做语义合并。重复事实保留首次 ID，合并最早创建轮次与最近使用轮次。
3. 不再按“最多 12 条事实”等常规数量上限删除独有的历史，也不截断结论文本。当前任务字段保持完整，供指代消解使用。
4. 去重后仍超预算时，保留较早事实并列出其 ID，交给语义压缩模块。默认保护最近 4 条事实，以及当前引用段落涉及的事实。规则不会为了达标而直接丢弃这些内容。
5. `hard_item_limit=1024` 仍是每个列表的紧急存储上限，各模式原有的存储保护继续保留。达到它时会裁剪并记录各字段丢弃数量；事实优先保留受保护条目。保护条目本身超过硬上限时也可能被裁剪。这一行为独立于正常 token 预算压缩。

`/memory` 和 Memory 阶段的 `/trace` 输出包含以下诊断：

| 字段 | 含义 |
| --- | --- |
| `budget.estimated_tokens` / `token_budget` | 当前记忆内容估算与预算 |
| `budget.over_budget` / `excess_tokens` | 是否仍超预算、超出多少 |
| `budget.status` | `within_budget`：估算达标；`needs_semantic_compression`：仍超预算且有可压缩的较早事实；`no_eligible_facts`：仍超预算，但没有可压缩的较早事实；`disabled`：该模式不启用自动压缩 |
| `budget.semantic_candidate_ids` / `semantic_summary_ids` | 可供语义压缩的较早事实及旧摘要 ID；是否已调用模型看本次语义压缩诊断 |
| `last_compression.rules_attempted` / `changed` | 本次是否执行了规则，以及内容是否确实减少 |
| `last_compression.before_tokens` / `after_tokens` / `tokens_saved` | 本次规则及紧急上限处理前后的估算大小 |
| `last_compression.hard_limit_dropped` | 紧急存储上限导致的各字段丢弃数量；正常情况下为空 |

`compression_count` 只在规则、紧急上限或语义压缩实际减少内容时增加；重复执行无变化不计数。`compressed` 表示会话曾发生过实际压缩，不代表当前已在预算内。读取旧会话时保留其已有计数，不追溯修正历史统计。

## 5. 模型语义压缩（第三步）

`MemoryStage` 复用 `ResearchPipeline` 已有的 `CompletionClient`，生产环境通过 `NativeProviderClient` 调用当前配置的模型、API 地址和凭证。无需另配摘要 API。实现位于 `pipeline/memory_compression.py`，不会调用检索工具或发送整段聊天记录。

1. 仅在 `compressed` 模式、规则处理后仍超预算且存在合格历史时触发。无客户端、预算已满足、没有合格历史时不调用 API。
2. 输入默认最多 16 条、JSON 最多 16,000 字符。只选择有完整来源的 `audited_claim` 及之前生成的 `semantic_summary`；不把旧版 `legacy_excerpt` 升级为已审查结论。当前引用涉及的事实和摘要受保护，最近 4 条事实也受保护。过长的单条输入会跳过，不截断正文。
3. 第一次调用 `MemoryCompress`，要求模型保留结论、限制条件、否定、数值和分歧，返回摘要文本及所覆盖的输入 ID。每个输入必须恰好被覆盖一次；遗漏、未知 ID、重复分配、空摘要或模型自填来源字段均被拒绝。
4. 程序依据原输入重建 `source_fact_ids`、`source_chunk_ids`、`source_paper_ids`，不接受模型编造来源。旧摘要再次合并时，继续保留最初事实的来源。先试算替换后的完整记忆；没有实际变短时直接拒绝，不再调用审查 API。
5. 第二次调用 `MemoryCompressAudit`，逐条检查摘要是否受所分配输入支持、限定条件是否保留，以及每条输入的实质信息是否被覆盖。缺少任何检查、返回否定或不确定、JSON 无效、API 异常，都保留原事实和摘要。
6. 两轮校验通过后才一次性替换所选历史，未选中的事实、当前任务及原始聊天不受影响。摘要保存稳定 ID、创建轮次和来源；提示词只使用摘要内容与论文/段落来源，不携带管理用 ID 和创建轮次。

每轮最多一次生成、一次审查，不对无效 JSON 进行修复重试。同一批输入与模型、预算相同，至少间隔 3 次记忆更新才重试，避免在持续失败或不可缩短时重复消耗 API。更换模型或输入发生变化会重新评估。模式恢复及会话存档会保留这个冷却状态。

`/memory` 和 Memory 阶段 `/trace` 的 `last_semantic_compression` 包含 `status`（`applied`、`failed`、`skipped`）、原因、输入 ID、压缩前后估算、调用次数、耗时和 API token 用量。额外 token 计入整轮用量。摘要失败不会撤销本轮已生成的回答或刚写入的事实；Memory 阶段完成状态与可选摘要的成功状态分开记录。

## 6. 验证与边界

预算仍是启发式估算。一次摘要只处理一个受限批次，且当前任务和近期事实受保护，因此成功压缩后也可能仍超预算；`budget` 会继续显示实际状态，不会强行删除受保护内容来宣称达标。两次模型检查也不能保证完全消除语义偏差。

专项测试覆盖正确替换、旧摘要继续合并、保护近期内容、来源伪造、漏项、审查失败、输出不缩短、API 异常、冷却重试及整轮 token 统计。真实 API 合成样本烟测记录见 [烟测记录](memory-compression-smoke.json)：使用项目已有 `deepseek-flash` 评测配置，2 次调用，记忆估算从 467 降到 381 tokens，仍高于 350 的测试预算；消耗 1296 输入、287 输出 tokens。这不等同于真实论文库的长期记忆一致性评测，也没有更改默认模型配置。

当前任务切换继续依赖已有 NLU 意图分类；原始聊天消息的存储与通用消息压缩逻辑不变。可以通过 `ResearchMemory(compression_token_threshold=..., recent_fact_limit=..., hard_item_limit=...)` 配置记忆策略；这些值随会话保存，本次没有增加全局 CLI 配置项。
