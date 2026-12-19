# 系统架构

## 1. 一轮问答如何执行

[Web 工作区](../web/app.py)和[命令行](../nano_claude.py)共用 [ResearchPipeline](../pipeline/orchestrator.py)。Web 另有任务队列、事件流和 SQLite 存储。评测可以注入检索器或模型客户端，显式指定策略。生产默认使用 `tools`。

| 顺序 | 负责模块 | 输入、输出与限制 |
|---|---|---|
| 1 | [会话](../pipeline/session.py)、[个人档案](../pipeline/profile.py) | 恢复消息和记忆。仅处理明确的档案修改，混合请求中的问题继续向下执行。 |
| 2 | [上下文](../pipeline/context_budget.py)、[意图识别](../pipeline/understanding.py)、[路由](../pipeline/routing.py) | 在预算内选择完整的消息和事实。判断是追问、论文问题、一般问题还是需要澄清。 |
| 3 | [工具循环](../pipeline/evidence_loop.py)、[混合检索](../retrieval/hybrid_search.py) | 工具在授权的论文范围内读段落。回答只能选本轮实际返回的段落。 |
| 4 | [生成](../pipeline/generation.py)、[论断核验](../pipeline/grounding.py)、[引用绑定](../pipeline/citations.py) | 草稿使用论文和段落标识。核验后按论文编号显示，每个引用按钮单独保存论断和段落。 |
| 5 | [记忆写入](../pipeline/memory_stage.py)、[会话存储](../web/session_store.py) | 记录有来源的事实。Web 把本轮消息、快照、执行记录和任务结果一起提交。 |

`planned` 使用[任务规划](../pipeline/planning.py)和[预算](../pipeline/budget.py)检查每项比较是否取证充分。`legacy` 使用[检索与反思循环](../pipeline/refinement.py)，支持既有实验。模型响应由[客户端](../pipeline/client.py)记录用量。排查拒答时，先看执行记录是否有错误，再看回答动作。取证失败触发的兜底提示不能算作正确拒答。

## 2. 论文和证据如何对应

1. [文档存储](../web/documents.py)管理原件、正文、版本与阅读定位。[论文库](../web/library.py)保留原有入口，[索引管理](../web/index_manager.py)负责初始化、构建、校验、发布和回滚。
2. 每次检索使用确定的索引版本。限定论文或章节时先计算可用段落，再在范围内分别召回向量和 BM25 候选，融合后重排。全库结果一致仍需单独检查限定范围的排序。
3. [来源映射](../retrieval/provenance.py)把片段与原文位置对应。[引用视图](../web/citation_views.py)和[笔记](../web/notes.py)按每次引用选择证据。旧回答缺少逐次定位时，按论文精度展示。禁止把同篇论文所有页分配给每个引用按钮。
4. 候选索引通过验证后才能切换。已有读者完成读取后再释放旧版本。索引回滚切换检索版本，数据库回退需要完整的升级前工作区备份。

## 3. 长会话和任务边界

[记忆](../pipeline/memory.py)保留当前研究对象、已核验事实和较早的摘要。历史记录用于理解追问，论文结论仍需证据支持。[压缩流程](../pipeline/memory_compression.py)先检查来源、覆盖和体积，再审查替换文本。近期事实和当前引用受保护。压缩触发阈值与实际发送上下文的预算分别计量。

[迁移](../web/migrations.py)按 SQLite `user_version` 升级已有会话。[快照](../web/snapshots.py)支持恢复和隔离损坏内容。问答读取近期窗口，导出历史仍可读取完整消息。命令行保存的 JSON 会话走独立兼容路径。

[任务调度](../web/jobs.py)串行执行问答，并独立调度导入、索引和回滚。取消请求通过检查点生效。已经发送的模型请求可能产生用量，已进入最终提交的任务无法取消。详情见[评测与运行限制](evaluation.md#第七阶段回归)。

## 4. 扩展入口

新增工具时在 [domain_tools.py](../domain_tools.py)定义参数和处理器，在 [tools.py](../tools.py)注册一次。问答工具白名单单独维护。注册表中存在的工具不会自动向论文问答开放。

新增代码从所属模块导入接口。旧的 [pipeline.stages](../pipeline/stages.py) 为历史调用方保留。调整协议时同时核对 Web、命令行、历史结果读取和[回归入口](development.md)。
