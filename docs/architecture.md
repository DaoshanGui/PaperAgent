# 系统架构

[网页](../web/app.py)和[终端](../nano_claude.py)共用 [ResearchPipeline](../pipeline/orchestrator.py)。排查单次问答时，先在网页展开“查看回答过程”或在终端输入 `/trace`。

| 要查的问题 | 代码入口 |
|---|---|
| 追问指向哪篇论文 | [上下文选择](../pipeline/context_budget.py) · [意图识别](../pipeline/understanding.py) · [路由](../pipeline/routing.py) |
| 为什么没找到证据 | [工具调用](../pipeline/evidence_loop.py) · [范围过滤与检索](../retrieval/hybrid_search.py) · [可选重排](../retrieval/evidence_ranking.py) |
| 回答和引用是否匹配 | [回答生成](../pipeline/generation.py) · [论断核验](../pipeline/grounding.py) · [引用绑定](../pipeline/citations.py) |
| 为什么没有记住结论 | [记忆写入](../pipeline/memory_stage.py) · [会话存储](../web/session_store.py) · [个人档案](../pipeline/profile.py) |
| 导入后为何搜不到或定位错误 | [原件管理](../web/documents.py) · [索引发布](../web/index_manager.py) · [原文定位](../retrieval/provenance.py) |

`--strategy` 决定如何取证，`--ranking` 决定候选段落顺序。检索先限定可用论文和章节，回答只能引用本轮取得的证据。

[启动选项](usage.md#启动选项) · [开发与测试](development.md) · [会话与恢复](memory.md)
