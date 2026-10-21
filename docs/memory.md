# 会话记忆：结构与规则压缩

已完成第一步的结构与写入改造，以及第二步的规则压缩和预算检查。尚未新增模型调用或实现语义摘要。

## 1. 存储结构

`state.research_memory` 使用 `schema_version: 2`，保存以下三部分。压缩模式、更新次数、压缩次数等配置和统计仍位于顶层。

| 字段 | 内容 | 更新方式 |
| --- | --- | --- |
| `active` | 当前论文 `papers`、实体 `entities`、约束 `constraints`、比较对象 `comparison_targets`、待解决问题 `unresolved_questions`、当前引用 `citations` | NLU 判断为 `new_search` 时清空旧任务焦点；追问时保留未提供的字段，有新值则替换 |
| `facts` | 通过回答证据审查的结论，包含完整文本和来源 | 新结论追加；相同文本和来源重复出现时更新最近轮次，并移至末尾 |
| `summary` | 未来用于保存较早内容的语义摘要 | 本步骤保持为空，不生成摘要 |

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
  → 记录压缩效果，标记仍需语义压缩的较早事实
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
4. 去重后仍超预算时，保留较早事实并列出其 ID，供第三步语义压缩使用。默认保护最近 4 条事实，以及当前引用段落涉及的事实。规则不会为了达标而直接丢弃这些内容。
5. `hard_item_limit=1024` 仍是每个列表的紧急存储上限，各模式原有的存储保护继续保留。达到它时会裁剪并记录各字段丢弃数量；事实优先保留受保护条目。保护条目本身超过硬上限时也可能被裁剪。这一行为独立于正常 token 预算压缩。

`/memory` 和 Memory 阶段的 `/trace` 输出包含以下诊断：

| 字段 | 含义 |
| --- | --- |
| `budget.estimated_tokens` / `token_budget` | 当前记忆内容估算与预算 |
| `budget.over_budget` / `excess_tokens` | 是否仍超预算、超出多少 |
| `budget.status` | `within_budget`：估算达标；`needs_semantic_compression`：仍超预算且有可压缩的较早事实；`no_eligible_facts`：仍超预算，但没有可压缩的较早事实；`disabled`：该模式不启用自动压缩 |
| `budget.semantic_candidate_ids` | 留给下一步语义压缩的较早事实 ID；此处不代表已经调用模型 |
| `last_compression.rules_attempted` / `changed` | 本次是否执行了规则，以及内容是否确实减少 |
| `last_compression.before_tokens` / `after_tokens` / `tokens_saved` | 本次规则及紧急上限处理前后的估算大小 |
| `last_compression.hard_limit_dropped` | 紧急存储上限导致的各字段丢弃数量；正常情况下为空 |

`compression_count` 只在规则或紧急上限实际减少内容时增加；重复执行无变化不计数。`compressed` 表示会话曾发生过实际压缩，不代表当前已在预算内。读取旧会话时保留其已有计数，不追溯修正历史统计。

## 5. 当前边界与下一步

规则处理完成后可能仍然超预算，这是可见的待处理状态，不是严格 token 上限保证。第三步将用模型压缩较早事实，写入带来源的 `summary`，再检查预算和摘要有效性。本次 `summary` 仍为空。

当前任务切换继续依赖已有 NLU 意图分类；原始聊天消息的存储与通用消息压缩逻辑不变。可以通过 `ResearchMemory(compression_token_threshold=..., recent_fact_limit=..., hard_item_limit=...)` 配置记忆策略；这些值随会话保存，本次没有增加全局 CLI 配置项。
