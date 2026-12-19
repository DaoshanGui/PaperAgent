# 独立留出集 H v1

本版收录 8 篇公开论文，按论文与原有 20 篇隔离。24 道单篇问题各有一个证据目标，4 道对照题各需两篇的独立证据。问题和中文参考结论由模型辅助编写，32 个证据区间均可在固定版本原文中定位，尚未经过独立人工语义复审。

| 本地文件名 | 原始论文与版本 |
|---|---|
| `dpr.pdf` | [Dense Passage Retrieval for Open-Domain Question Answering (2004.04906v3)](https://arxiv.org/abs/2004.04906v3) |
| `rag.pdf` | [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (2005.11401v4)](https://arxiv.org/abs/2005.11401v4) |
| `lostmid.pdf` | [Lost in the Middle: How Language Models Use Long Contexts (2307.03172v3)](https://arxiv.org/abs/2307.03172v3) |
| `react.pdf` | [ReAct: Synergizing Reasoning and Acting in Language Models (2210.03629v3)](https://arxiv.org/abs/2210.03629v3) |
| `cot.pdf` | [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models (2201.11903v6)](https://arxiv.org/abs/2201.11903v6) |
| `consistency.pdf` | [Self-Consistency Improves Chain of Thought Reasoning in Language Models (2203.11171v4)](https://arxiv.org/abs/2203.11171v4) |
| `tot.pdf` | [Tree of Thoughts: Deliberate Problem Solving with Large Language Models (2305.10601v2)](https://arxiv.org/abs/2305.10601v2) |
| `fid.pdf` | [Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering (2007.01282v2)](https://arxiv.org/abs/2007.01282v2) |

## 使用约定

1. 开发和选择参数仅使用 R。H 用于方案确定后的最终对照，保留首轮结果。后续如根据 H 的错题调整策略，需要新的留出集评估泛化。
2. [清单](manifest.json)固定论文版本、PDF 字节、切块结果和[题集](questions.jsonl)的 SHA-256。证据区间使用段落内 Python 字符偏移，左闭右开。构建时从本地还原并校验完整引文，Git 不收录 PDF、论文全文和向量索引。
3. 运行 `python -m eval.holdout validate` 检查清单及题目、论文分离。另用 `prepare` 和 `score` 验证原文和排名，详见[评测指南](../../docs/evaluation.md)。新版本需要独立目录和清单，禁止重写 v1。
4. 检索只接收查询文本，标签不进入检索。这里的 8 篇论文单独建库，样本规模和检索难度与 R 都不同，只做同一集合内的对照。
