# 如何评测长对话记忆

这组实验比较四种设置：关闭记忆、保留记忆不压缩、仅去重、去重加模型摘要。主要观察旧信息是否保留下来、后续问题能否答对，以及 token 用量。

## 1. 准备数据

`eval/data/long_memory.jsonl` 包含 6 组对话，每组 16 轮，共 96 轮。第 1、2 轮引入目标论文信息，中间穿插其他论文问题，第 8、12、16 轮再问早期内容。这 18 个延迟问题称为“探针”。

在项目根目录启用虚拟环境，完成 README 中的示例论文下载和索引构建，然后检查数据：

```bash
python -m eval.long_memory_data --validate-only
python -m eval.run_long_memory --dry-run
```

第一条核对数据与论文原文，第二条显示实验计划。两条命令均不调用 API。

测试数据由脚本生成，评分标准待人工复核。先检查 18 个探针的参考原文和评分要求，再运行完整实验。

## 2. 先跑一组对话

配置好 `.env` 后运行：

```bash
python -m eval.run_long_memory \
  --suite replay --model deepseek-flash --conversation-limit 1 \
  --output-dir eval/results/long-memory-pilot
```

这会调用 API，并在指定目录保存结果。先检查 `summary.json` 中是否发生了压缩，再打开 `review_queue.json` 对照原文、回答和评分。

`--judge-model` 可单独指定评分模型，省略时使用被测模型。使用另一家供应商的模型时，还需配置其 API 密钥。

## 3. 选择实验方式

| 参数 | 做什么 | 用来判断什么 |
| --- | --- | --- |
| `--suite replay` | 向各组写入相同事实，再测试延迟问题 | 压缩是否保留了信息 |
| `--suite e2e` | 完整执行理解问题、检索、回答和记忆更新 | 整个问答流程的效果 |
| `--suite both` | 两种都运行 | 分别比较记忆模块与完整流程 |

`replay` 的探针回答不写回历史，防止后续探针从前一次测试答案中得到提示。`e2e` 保持正常问答行为，并记录是否重新检索到了目标段落。

默认运行以下四组，也可以用 `--variants on rules semantic` 选择其中几组：

| 设置 | 行为 |
| --- | --- |
| `off` | 关闭结构化记忆，仍使用近期聊天 |
| `on` | 保留记忆，不自动压缩 |
| `rules` | 只做规则去重 |
| `semantic` | 先去重，再按需调用模型生成摘要 |

## 4. 运行完整实验

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
python -m eval.run_long_memory \
  --suite both --model deepseek-flash --repeats 2 \
  --output-dir eval/results/long-memory-full
```

单次完整 `replay` 包含 384 个条件轮次和 72 次探针评分；`both` 翻倍，`--repeats 2` 再翻倍。问答和摘要还会产生额外 API 调用。

默认记忆预算为 512 tokens。想观察更频繁压缩的表现，可以加 `--budget 256 --recent-facts 4`，并用新结果目录单独保存。

## 5. 读懂结果

| 文件 | 内容 |
| --- | --- |
| `plan.json` | 实验规模、模型和预算 |
| `summary.json` | 各组回答成功率、记忆保留率、压缩次数与 token 汇总 |
| `review_queue.json` | 探针原文、回答和评分，供逐题检查 |
| `dialogues/*.json` | 每组对话的逐轮记忆；完整流程还保存执行记录 |
| `records.json` | 全部逐轮结果 |
| `invocation_usage.json` | 本次命令新发出的 API 调用和已报告用量 |
| `calls/` | API 响应缓存 |

按下面顺序比较：

1. 看探针之前是否实际压缩了目标事实。没有覆盖到压缩的样本，其相关统计显示为 `null`。
2. 看 `memory_preserved` 和 `answer_correct`：前者检查记忆保留了什么，后者检查最终回答是否正确。
3. 查看答错样本，重点核对数字、限制条件、否定和论文归属。
4. 比较质量接近的组的 token 用量。任务、摘要和评分用量分别统计；本次新增用量看 `invocation_usage.json`。
5. 对完整流程查看 `gold_retrieved`，判断回答是否通过重新检索找回了目标段落。

成功率按全部计划探针计算，运行失败的样本也在分母中。`replay` 与 `e2e` 分开报告。

## 6. 中断后继续运行

每完成一组对话会保存结果。中断后运行相同命令，程序复用已完成对话和成功的 API 缓存。已经保存的失败对话也会保留；需要重测时使用新目录。

修改代码、数据、模型配置、预算或索引后，给 `--output-dir` 换一个目录，保存为新实验。比较延迟时也使用新目录，避免缓存影响计时。
