# 系统架构

[网页](../web/app.py)和[终端](../nano_claude.py)共用 [ResearchPipeline](../pipeline/orchestrator.py)。排查单次问答时，先在网页展开“查看回答过程”或在终端输入 `/trace`。

| 要查的问题 | 代码入口 |
|---|---|
| 追问指向哪篇论文 | [上下文选择](../pipeline/context_budget.py) · [意图识别](../pipeline/understanding.py) · [路由](../pipeline/routing.py) |
| 多篇论文如何分别取证 | [名称与别名](../pipeline/entities.py) · [问题拆分](../pipeline/paper_tasks.py) · [分篇核验](../pipeline/planning.py) |
| 为什么没找到证据 | [工具调用](../pipeline/evidence_loop.py) · [范围过滤与检索](../retrieval/hybrid_search.py) · [可选重排](../retrieval/evidence_ranking.py) |
| 何时补读，如何减少重复输入 | [段落选择与去重](../pipeline/passages.py) · [调用预算](../pipeline/budget.py) |
| 回答和引用是否匹配 | [回答生成](../pipeline/generation.py) · [论断核验](../pipeline/grounding.py) · [引用绑定](../pipeline/citations.py) |
| 点击引用后如何高亮原句 | [跨段合并](../pipeline/passages.py) · [原文坐标](../retrieval/provenance.py) · [阅读器定位](../web/citation_views.py) |
| 为什么没有记住结论 | [记忆写入](../pipeline/memory_stage.py) · [会话存储](../web/session_store.py) · [个人档案](../pipeline/profile.py) |
| 如何管理论文和版本 | [书目与回收站](../web/catalog.py) · [原件管理](../web/documents.py) · [索引发布](../web/index_manager.py) |
| 如何搜索原文和笔记 | [本地搜索](../web/search.py) · [笔记中心](../web/note_center.py) · [阅读器](../web/reader.py) |
| 如何整理跨会话证据 | [研究项目](../web/projects.py) · [证据矩阵](../web/matrix.py) · [表格导出](../web/matrix_export.py) |
| 如何管理工作区 | [用量与预算](../web/usage_center.py) · [数据备份](../web/backup.py) · [界面偏好](../web/static/appearance.js) |

`--strategy` 决定如何取证，`--ranking` 决定候选段落顺序。检索先限定可用论文和章节，回答只能引用本轮取得的证据。

[启动选项](usage.md#启动选项) · [开发与测试](development.md) · [会话与恢复](memory.md)
