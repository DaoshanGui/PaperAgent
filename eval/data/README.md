# 评测数据

| 文件 | 数量 | 用途 |
| --- | --- | --- |
| M.jsonl | 120 turns | 30 组四轮主对话 |
| I.jsonl | 100 | 五类意图识别 |
| R.jsonl | 100 | 检索开发集，比较段落命中、原文覆盖与语义支持 |
| B.jsonl | 55 | 边界路由 |
| E.jsonl | 70 turns | 从主对话选出的端到端计分轮次 |

1. 以上五组数据来自同一批公开论文，题目由模型辅助构建，人工语义复核尚未完成。各组存在关联，独立留出评测另用 H。
2. `python -m eval.validate_datasets` 检查数据结构及证据 ID，需要先建立论文索引。
3. `python -m eval.build_research_data` 从 `eval/question_bank/` 中的固定题库重建数据。删除题库后再运行会重新调用模型，产生费用及不同的问题。
4. 生成或校验人工复核表的方法见 [复核说明](../review/README.md)。运行命令见 [评测指南](../../docs/evaluation.md)。

## 独立留出集 H

[H v1](../holdout_v1/README.md)单独存放，使用与主库分离的 8 篇论文。24 道单篇题和 4 道双篇题共包含 32 个证据目标。先在 R 上确定参数，再用 H 评估固定方案。如果根据 H 的错题调整策略，后续验证需另选留出题。

从项目根目录运行 `python -m eval.holdout validate`，可离线检查题集摘要、论文和问题的分离情况。验证正文区间与检索排名还需[准备独立索引](../../docs/evaluation.md#使用独立题集)。

## 论文名称与别名

[别名题集](../entity_v1/README.md)包含 4 道双论文问题，涉及另外 8 篇论文。运行 `python -m eval.holdout validate --entity` 检查题集，按[多论文问答指南](../../docs/evaluation.md#多论文问答)回放取证过程。

## 长对话补充集

`long_memory.jsonl` 包含 6 组各 16 轮的独立对话和 18 个记忆检查点。运行 `python -m eval.long_memory_data --validate-only` 校验数据，运行 `make check-compression` 检查压缩后的记忆。
