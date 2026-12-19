# 评测指南

## 按任务查找

| 目标 | 入口 | 运行条件 |
|---|---|---|
| 检查代码和默认排名 | [离线回归与检索基线](#第一阶段基线) | `make check` 可直接运行。`make baseline` 和 `make check-scope` 需要示例索引与模型缓存。 |
| 核对原文或语义支持 | [证据评测](#第九阶段证据评测) | 题集检查、原文定位和已有收据复算可离线运行。新语义判定会调用付费模型。 |
| 对比默认和可选排序 | [检索对照](#第十阶段检索对照) | 先在开发集选方案，再验证留出集。两组均可用本地模型完成排序。 |
| 复核完整问答 | [正式 Agent 回放与在线样本](#第八阶段回归) | 回放需已有归档。真实模型问答另行计费。 |

从项目根目录运行命令，先按[开发指南](development.md)准备依赖。题集、校验清单和基线摘要随代码发布。论文全文、索引、模型缓存、历史回放及在线收据保留在本地，克隆仓库后不会自动获得。

## 第一阶段基线

### 1. 离线回归

在项目根目录运行 `make check`。默认使用 `.venvs/paperagent/bin/python`，找不到时使用 `python3`。可以用 `make check PYTHON=/path/to/python` 指定已有环境。GitHub Actions 在 macOS 和 Python 3.11 上根据 `requirements.lock.txt` 安装依赖，运行同一条检查命令。Ruff 检查全库语法和未定义名称，对评测、测试和新增核心模块执行 Pyflakes 检查。mypy 严格检查领域接口、证据定位、引用、文档和索引模块，范围见 [pyproject.toml](../pyproject.toml)。最后运行完整 pytest 测试集，无需密钥、模型权重或下载论文。

改动前的提交 `2d1b5dd` 在未下载语料的工作树中有 500 项通过，1 项跳过。缺少 `corpus/chunks.jsonl` 时，220 轮 Token 评测的输入构建测试会明确跳过。统计时请把通过、跳过和已知失败分开。

第一阶段记录的 7 个问题都已改为普通回归测试。第二阶段修复前 4 项，第三阶段修复后 3 项。可单独运行 `python -m pytest tests/test_known_regressions.py -q` 复核[引用、会话与个人档案用例](../tests/test_known_regressions.py)。

| 序号 | 第一阶段记录的行为 | 处理结果 |
|---|---|---|
| 1 | 只有元数据的示例论文阻止新上传的有效文档建立索引 | 已修复 |
| 2 | 首次启动后下载的示例全文在重启时没有同步 | 已修复 |
| 3 | 没生成段落的短文档仍显示已索引 | 已修复 |
| 4 | 限定论文检索会遗漏全库排名第 21 的唯一合格段落 | 已修复 |
| 5 | 带空格的合法引用通过审核后未进入记忆 | 已修复 |
| 6 | 无法识别的记忆版本会阻断会话指标读取 | 已修复 |
| 7 | 包含研究问题的档案声明会吞掉后续找论文请求 | 已修复 |

[长对话回归](../tests/test_long_memory.py)用固定的回答和核验结果，分别测试 `[论文/段落]` 和 `[论文 / 段落]`。每种格式覆盖 6 组对话的 78 轮写入和 18 个追问点。每次写入后用 JSON 保存和恢复，追问点只读取既有记忆，核对原文、论文及段落是否仍然对应。测试使用 `on` 模式，不调用模型 API，不评价回答质量或语义压缩效果。

### 2. 检索排名复核

按[示例论文与终端](usage.md#示例论文与终端)准备 20 篇公开示例论文和索引。建索引会加载 BGE-M3。若尚未缓存重排模型，请在联网时从项目根目录执行一次下方命令。它会加载项目指定版本的 `BAAI/bge-reranker-base`，不需要问答密钥。

```bash
python - <<'PY'
from pathlib import Path
from retrieval.rerank import get_reranker

get_reranker(cache_dir=Path(".cache/models"))
PY
```

`make baseline` 先校验 M、I、R、B、E 及长对话数据，再用 CPU 检索并校验排名和原文覆盖。可用 `CACHE_DIR` 覆盖缓存目录。为保留原始结果，输出目录须为新目录。下面第二条命令只读已有结果。

```bash
make baseline OUTPUT_DIR=eval/results/cpu-run-01
make verify-baseline OUTPUT_DIR=eval/results/cpu-run-01
```

[冻结记录](../eval/baselines/retrieval_2d1b5dd.json)来自修改前的 `2d1b5dd`。R 集有 100 道原始查询，每题只标记一个目标段落。直接用原始查询检索，不做英文改写。Hit@K 表示目标出现在前 K 个结果中的题目比例。[历史实验](#5-如何解读本次结果)的 Recall@5 为 39.98%，衡量 50 道验证题中多个相关段落的平均召回率。两项指标的分母和标注不同。

| 检索方式 | 有效题数 | Hit@1 | Hit@5 | Hit@10 |
|---|---:|---:|---:|---:|
| 稠密检索 | 100/100 | 27% | 57% | 72% |
| 混合检索 | 100/100 | 13% | 43% | 58% |
| 混合检索加重排序 | 100/100 | 30% | 65% | 83% |

校验器核对题集摘要、语料指纹、模型版本和检索参数，从 `per_sample.jsonl` 独立重算命中率并核对 `summary.json`。它还按题号核对目标排名，以及各组前 10 个段落 ID 和顺序的摘要。缺题、重复、执行异常、目标变化或排序变化均返回非零退出码。平台或模型引起的排序差异需逐题检查。基线不会自动更新。

### 3. 反思实验

两个运行入口共用 30 道题、固定的标注查询和同一组反思开关。24 道可回答题在第一次检索时尝试移除目标论文，另 6 道题需要因证据不足拒答。`first_pass_removed` 只统计确实删掉候选的有效题，候选原本未包含目标论文时不会虚报干预成功。

| 模式 | 反思行为 | 允许检索次数 | 脚本对照实际检索次数 |
|---|---|---:|---:|
| `off` | 停用反思模型，有证据时尝试回答 | 1 | 30 |
| `no_retry` | 判断证据充分性，禁止重试 | 1 | 30 |
| `on` | 按反思决策最多重试一次 | 1 至 2 | 60 |

[离线对照记录](../eval/baselines/reflection_controls.json)和[回归测试](../tests/test_reflection_evaluation.py)使用真实编排器、合成候选和脚本回复。旧程序每组 30 次都降级成澄清，检索 0 次，却按是否拒答给出 80%。这批旧分数作废。修复后，脚本在 `on` 组强制重试，故意给出错误澄清，验证路径通过且决策得分为零。真实模型可以在第一次取得充分证据时直接回答。离线对照仅验证执行和评分逻辑。

完成索引和密钥配置后，可单独运行真实模型实验。以下命令会消耗 API 额度。

```bash
python -m eval.run_rebuild --suite reflect --device cpu --output-dir eval/results/reflect-run-01
```

1. 查看 `per_sample.jsonl` 中的 `status`、`trace_status`、`error` 和 `evidence_strategy`。反思消融测的是 `EvidenceRefiner`，线上工具调用路径使用 `LocalEvidenceLoop`，后者另有离线流程测试。组件分数只适用于被测路径。
2. `ok` 表示执行有效，程序错误或执行路径不符记为 `failed`，流水线回退记为 `degraded`。依赖失败历史的后续轮次标为 `skipped`，长对话脚本沿用 `blocked`。结果仍保留在请求总数中。执行未完成时命令返回非零，单纯决策错误由指标反映。
3. `accuracy` 按有效请求精确匹配动作，`accuracy_all_requested` 按全部请求计分。没有有效请求时前者为 `null`。澄清、拒答和回答分别计分。`pipeline_success_all_requested` 还要求路由、检索和引用都满足标注，无法据此单独判断回答语义是否正确。
4. `run_rebuild` 会校验断点摘要和样本完整性。代码、配置、题集或索引变化时使用新目录。原目录中的失败记录不会因续跑变为成功。E 集是 M 集中的 70 轮，连续对话评测利用压缩记忆组同轮结果，不在记忆 Token 统计中重复计费。
5. 这些数据使用模型辅助标注，仍待[人工语义复核](../eval/review/README.md)。检索排名和脚本验证都不能证明真实用户问答质量。

## 第二阶段回归

1. `make check` 运行[论文库与索引测试](../tests/test_library_index.py)及[范围检索测试](../tests/test_scoped_retrieval.py)。使用临时工作区、固定向量、真实分段、FAISS 和 BM25 文件。测试覆盖旧工作区补全、去重、无有效段落、构建中新增文档、文件损坏和 SQLite 提交失败。网页测试还核对在线导入结果和逐篇索引状态。
2. `make baseline` 继续使用第一阶段冻结的 R 集和全库排名。第二阶段的 300 组前 10 名段落 ID 和顺序与基线相同。
3. `make check-scope` 用同一份语料和稠密模型执行[限定范围复核](../eval/verify_scope.py)。每道题先对全部段落排序，再只保留指定论文的前 5 名，逐项核对限定检索返回的段落和顺序。R 集每题检查目标论文，另对 R-001 检查其余 19 篇，合计 119 组。使用第一阶段代码 `36b5535` 时有 100 组一致，第二阶段有 119 组一致。该检查使用已知论文 ID，只衡量范围过滤和排序。

网页索引的 `paper_count` 统计实际有段落的论文，`skipped_papers` 列出跳过的论文和原因。`missing_text` 表示缺正文，`no_chunks` 表示去重或分段后没有保留段落。新构建的索引会记录并核对 FAISS、向量编号和 BM25 文件摘要。已有的 v2 索引仍可读取，缺少文件摘要的旧索引只做现有语料、编号、版本与数量校验。重新构建后可获得完整的文件校验。

## 第四阶段回归

1. 运行 `python -m pytest tests/test_contracts.py tests/test_provenance.py tests/test_source_map.py -q`。测试在临时目录创建两页 PDF，两页包含相同的开头和不同的结论。使用固定向量和脚本问答，实际构建 FAISS 和 BM25 文件，通过 Web 接口验证位置、笔记、重建和重启。另检查 Unicode 归一化、跨页、重叠段落、旧会话、版本变化和损坏的回滚副本。
2. 在网页复核同一论文两处 `[1]` 时，分别点击引用，核对当前高亮和对应结论。各存一条笔记，刷新后从“本篇笔记”依次打开，确认页码、摘录和结论各自一致。手工划线仍可独立保存。
3. 运行 `make check`、`make baseline` 和 `make check-scope`。后两项需要冻结语料和本地模型，分别核对 300 份全库排名及 119 组限定范围排名。检索排名不评价生成模型是否正确概括证据。

### 位置与历史数据

[文档处理器](../web/documents.py)读取原文，分段时通过[位置映射](../retrieval/provenance.py)保留页码和页内字符范围。页码从 1 开始，偏移按阅读器文本的 Unicode 码点从 0 起算，范围为左闭右开 `[start, end)`。文档版本取原文件的 SHA-256，没有文件时取正文摘要。证据版本由文档版本、段落编号、段落文本和位置共同确定。

回答的 `references` 按论文编号，`citations` 按每次出现记录结论和原文范围。`span` 定位到引用的证据段落，可能跨页或包含多句话。`paper` 只定位到论文。没有原件、旧索引缺少版本或无法对齐时不猜测位置。旧会话读取时保留历史内容，重建索引只影响后续问答。保存引用笔记时服务端复核回答、引用、文档版本、范围和原文摘录，删除会话后已保存的笔记仍然可读。

### 索引回滚

[索引管理器](../web/index_manager.py)在新目录构建，验证文件和版本后在 SQLite 事务内切换索引与论文覆盖状态。工作区保留上一份通过检查的副本。已开始的问答继续使用原索引，最后一个读取者释放后再清理。网页使用单进程工作区，启动时检查带版本的索引，原件变动或丢失的文档会暂停检索。

点击“回滚索引”或提交 `POST /api/library/index/rollback` 后，后台任务会检查上一版的文件、论文覆盖和可用的文档版本。校验失败时保留当前索引。回滚后新增论文仍在库中，在下一次更新索引前可能不参与检索。旧索引受限于当时保存的校验信息，无法补验缺失的文档版本。

## 第五阶段回归

网页、终端、端到端问答与长会话评测都通过 [ResearchPipeline.build](../pipeline/orchestrator.py) 构建 Agent。替换模型客户端或检索器不会切换取证策略。传入的客户端必须支持所选策略，只有文本补全能力的脚本需要显式使用 `strategy="legacy"`。

| 参数 | 取证方式 | 使用场景 |
|---|---|---|
| `tools` | 正式的本地工具循环，最多 4 次只读工具调用 | 默认策略 |
| `legacy` | 固定检索、重排和反思，受二次检索次数限制 | 历史对照和反思消融 |
| `planned` | 在工具循环中按论文和子问题查找证据，执行分档预算 | 主动选用的实验策略 |

`python -m web`、`python nano_claude.py`、`python -m eval.run_evaluation`、`python -m eval.run_rebuild` 和 `python -m eval.run_long_memory` 均可加 `--strategy planned`。该参数影响论文问答路径。反思消融和历史固定证据 Token 实验显式使用 `legacy`，检索组件、记忆回放和单独的意图评测不执行完整 Agent。

### 1. 运行对照

1. 使用 `make check` 运行旧基线和[策略、预算、断点与草稿测试](../tests/test_agent_runtime.py)。继续使用 `make baseline` 和 `make check-scope` 复核实际检索模型与冻结排名。
2. 运行 `make check-agents OUTPUT_DIR=eval/results/agent-run-01`。使用两篇虚构论文、五组固定响应和三种策略，共 15 次执行。脚本故意让模型在缺少第二篇论文时仍返回完整回答，以检查策略是否发现证据缺口。通用概念、单篇问答、证据齐全的比较和无依据的提问也有独立用例。
3. 真实模型对照可运行 `python -m eval.compare_agents --provider --output-dir eval/results/agent-provider-01`。这会读取 E 集、调用付费模型，并将公开评测材料发送到已配置的服务商。每道题依次运行三种策略，轮换先后顺序，共 70 × 3 次。可用 `--rates 输入单价 输出单价` 提供每百万 Token 单价。只在用量完整时估算费用。
4. 检查新目录中的 `run_config.json`、`per_sample.jsonl` 和 `summary.json`。保留全部失败和降级记录。对照使用相同问题、历史、模型和可用语料，分别披露各策略的预算。输入 Token 估算和服务商报告的实际用量分列。输入相同的缓存命中仍计入逻辑调用和 Token，长会话评测另记新发请求。更改策略后请使用新目录。
5. `pipeline_success_all_requested` 同时要求执行有效、意图正确、取得目标证据、回答动作和引用正确。检查通过不能证明答案语义正确。分别复核错答、误拒、事实支持和剩余问题，再检查成本和 P50、P95 延迟。脚本的延迟只反映本地处理时间。真实对照完成前保持默认策略不变。

### 2. 规划和预算

[规划模块](../pipeline/planning.py)复用当轮意图识别，按可追溯的论文名称和子问题生成任务，不单独请求规划模型。若没有显式比较对象，仅在已解析的名称能唯一匹配到至少两篇不同论文时，才按这些论文拆分任务。

每次读取后记录候选段落，再分别记录选用及通过审查的段落。引用必须来自当前轮真实取得的证据。多项任务共用段落时，事实审查还需指明回答了哪些任务。未获得完整支持时只回答已有证据的部分，标出缺口。无可核验结论时不写入论文事实。

| 任务 | 工具上限 | 模型调用上限 | 输入 Token 上限 | 时间上限（秒） |
|---|---:|---:|---:|---:|
| 直接解释 | 0 | 6 | 16000 | 60 |
| 目录查找和导入 | 3 | 8 | 64000 | 120 |
| 简单论文问答 | 3 | 10 | 32000 | 90 |
| 深入分析 | 6 | 14 | 64000 | 150 |
| 多论文比较 | 10 | 18 | 96000 | 210 |
| 综合研究分析 | 15 | 24 | 128000 | 300 |

这些数值是待校准的实验设置。可在运行配置的 `agent_budget` 中用 `max_tool_calls`、`max_model_calls`、`max_input_tokens` 和 `max_seconds` 设置更低的非负整数上限。目录按每个搜索来源或一次批量导入计一次操作。工具用完后可以在模型预算内做最后一次无工具取证判断，生成、修复、审查和记忆压缩共用模型预算。

[预算模块](../pipeline/budget.py)在调用前估算输入，结束时按服务商报告修正，缺少报告时保留估算。时间和 Token 限制在调用边界检查。已经发出的请求可能超出预估或超过截止时间，系统停止后续调用，不强行中断正在进行的网络操作。网页“查看回答过程”和终端 `/trace` 显示缺口与消耗，`/trace --full` 还可查看完整记录。草稿只供预览，正式引用与记忆在审查后发布。

## 第六阶段回归

### 1. 长会话和上下文

运行 `make check-memory`。它在临时目录使用正式 Web 问答路径、原生工具协议和 SQLite 存储，模型响应固定。无需下载论文、配置密钥或打开个人工作区。[脚本](../eval/session_growth.py)使用 `on` 模式关闭自动摘要，单独检查消息、事实和实际送入上下文的内容。前 20 轮各写入一条有条件限制的合成结论，其余轮次重复最后一条。工作区在第 100、500 轮分别关闭并重开。

| 检查项 | 100 轮 | 500 轮 |
|---|---:|---:|
| 第五阶段执行记录，约 MB | 3.32 | 41.49 |
| 第六阶段执行记录，约 MB | 0.88 | 4.38 |
| 重开后的消息数 | 200 | 1,000 |
| 带原始限定条件与来源的结论 | 20/20 | 20/20 |
| 上下文峰值估算 / 测试预算 | 1,010 / 1,024 | 1,010 / 1,024 |
| 追问第一个实验时选回原结论 | 通过 | 通过 |

对照基线为 `44c3db8`，使用相同的合成输入和固定响应。每次将 `job_traces.trace` 转为 BLOB 后累加字节数，1 MB 按 1,000,000 字节计算。计时字段会引入少量波动。脚本要求后一个检查点的每轮平均记录体积最多增加 10%。此统计只覆盖执行记录，不含 SQLite 页、日志、消息、笔记、快照或论文库。两个检查点各保留两份快照。

估算范围包括近期聊天和结构化续问上下文。核对第一条结论时，检查预算筛选后的完整文本。模型是否能正确复述以及真实 API 费用需要另外评测。自动摘要的来源保留、限定条件审查和失败回退由[压缩测试](../tests/test_memory_compression.py)及[重启恢复测试](../tests/test_session_store.py)覆盖。

### 2. 升级与异常恢复

1. `make check` 包含旧库升级、故障回滚、快照损坏、消息缺失、过期写入、档案、笔记和 CLI 导入导出测试。原有测试集和冻结排名文件保持不变。
2. 运行 `python -m web.check_sessions --data-dir 路径` 只读检查已有数据库。退出码 0 表示当前记录一致。检查器会报告版本、各表数量、损坏副本数量和问题编号，不输出对话正文。未升级的版本会报告版本不兼容。
3. 继续运行 `make baseline`、`make check-scope` 和 `make check-agents`，分别核对三种检索模式、限定范围和三种 Agent 策略。`python -m eval.run_long_memory --suite both --dry-run` 只校验数据和计算实验规模。去掉 `--dry-run` 会调用付费模型。

## 第七阶段回归

### 1. 性能对照

对照版本为第六阶段 `c4c667e`。使用相同的合成文档、临时工作区及离线模型响应。表内读盘次数只统计查询期间的反序列化，索引发布仍需校验磁盘文件。浏览器使用 1400 × 900 的视口，统计阅读区内的 HTML 元素，包含文字层。

| 场景 | 第六阶段 | 第七阶段 |
|---|---:|---:|
| 同版本建立 10 个检索器，分别发起一次混合检索 | FAISS 和 BM25 各读取 10 次 | 各读取 1 次 |
| 20 个单片段文档新增 1 篇，送入编码器的片段 | 21 | 1 |
| 问答页就绪后空闲 4.2 秒的 API 请求 | 2 | 0 |
| 打开 100 页 PDF，首屏保留的页数与元素数 | 100 页，41,852 个 | 2 页，829 个 |
| 滚到同一 PDF 末尾，保留的页数与元素数 | 100 页，41,852 个 | 2 页，847 个 |

1. `make check-performance` 在临时目录构建真实 FAISS、BM25 和 SQLite，使用固定编码器计数。[回归测试](../tests/test_index_performance.py)还覆盖并发冷启动、同路径文件替换、片段增删与重排、种子和模型修订变化。
2. `make check-vectors CACHE_DIR=.cache/models` 还使用本机 BGE-M3 执行三次 CPU 构建。在 3 篇单片段论文上新增第 4 篇，逐次送入模型 3、1、4 个片段，最后一次强制全量重建。前三个向量要求完全相同，增量和全量比较的最大绝对误差要求小于 `1e-5`，本次为 0。样本规模和机器环境会影响耗时，这些计数不能换算为线上吞吐量。
3. 同一进程最多缓存 12 项片段表或检索对象。路径、文件状态、索引版本及相关模型配置共同决定能否命中。重建前检查上一版的摘要、向量 ID、模型名称、固定修订和种子，再按论文 ID 与完整片段文本复用向量。无校验摘要或未固定模型修订时，不从旧索引提取向量。强制重建绕过复用。每次构建重新生成 BM25、片段来源和向量顺序。
4. 论文发现候选超过 20 篇时，先对标题和简介做 BM25 排序，再交错分组，每批最多 20 篇。分批判断覆盖全部候选，结果仅合并各批确认的论文，最后应用请求数量限制。大目录可能需要更多模型调用。任一批失败会报告查找未完成，原有调用预算继续生效。

### 2. 调度和取消

问答串行执行，文档导入、建索引和回滚使用独立线程。回滚优先于排队中的导入和构建，导入和构建保持提交顺序。模型推理按批共享，问答可能等待当前编码批次。发布前核对原文和索引，旧目录在最后一名读取者退出后清理。

网页可取消排队中或运行中的任务。默认时限从提交起算，包含排队时间。可在用户配置的 `job_timeout_seconds` 对象中覆盖各类秒数，0 关闭对应时限。默认值如下。

```json
{"job_timeout_seconds": {"chat": 600, "index": 3600, "import": 300, "rollback": 300}}
```

取消和超时会结束前端等待。已经发出的网络请求或正在运行的模型批次要在返回后才能释放工作线程，仍可能产生费用。下一处检查会停止后续步骤。已单独写入的档案或已下载入库的原文保留。回答写入、索引切换等最终提交开始后，取消接口返回 409。详见[任务调度测试](../tests/test_job_scheduling.py)。

### 3. 浏览器自动化

准备 Node.js、Playwright 和 Chromium。已安装 Playwright 且模块可由 Node 解析时直接运行 `make check-browser`。也可以设置 `CHROME_PATH` 指向已有 Chrome 可执行文件。首次在项目缓存内安装依赖可运行下面的命令，安装需要联网。

```bash
npm install --prefix .cache/browser --no-save playwright
.cache/browser/node_modules/.bin/playwright install chromium
NODE_PATH="$PWD/.cache/browser/node_modules" make check-browser
```

[测试服务](../tests/browser_fixture.py)仅在回环地址启动，自动清理临时工作区。[浏览器脚本](../tests/browser.cjs)限制页面访问本地服务，核对空闲请求、首尾和中间页、选区、草稿隔离、同号引用、笔记重开、SSE 断线恢复、取消、历史节点保留及索引回滚。该命令与 Python 测试分开运行。

1. 阅读器先取 `/reader/manifest`，再按需读取带版本号的页面布局和图片。已变化的版本返回 409。兼容接口 `/reader` 仍能返回全部页面，工作台不再调用它。
2. 首次打开会话加载完整记录，后续从最近连续结束的任务 ID 请求 `?after=...`。事件连接只跟踪活动任务，失败后仅探测对应任务并重连。切换会话、窗口重新获得焦点等操作可触发刷新。
3. 回归前六阶段时继续运行 `make check`、`make baseline`、`make check-scope`、`make check-agents` 和 `make check-memory`。保留原有题集、冻结排序和长会话增长限制。浏览器与策略回放均使用固定模型响应，无法衡量真实在线回答质量。

## 第八阶段回归

### 1. 验证范围

原版为 `2d1b5dd`，上阶段为 `70b2598`。本阶段先清理重复注册、修正引用计分，再用在线样本定位并修复取证决策兼容性。沿用默认 `tools` 策略、原题集、20 篇论文、1,759 个片段和原模型修订。所有自动评分都保留执行失败的分母。

| 检查 | 结果 |
|---|---|
| `make check` | 从 697 项增加到 724 项，准备语料后全部通过。无语料的干净副本 723 项通过，1 项跳过。Ruff 和 25 个文件的严格类型检查通过。 |
| `make baseline` | R 集 100 题 × 3 种模式，300 组前十名及 Hit@1/5/10 与冻结记录一致。向量、混合、混合加重排的 Hit@5 依次为 57%、43%、65%。 |
| `make check-scope` | 119/119 个限定范围结果与穷举一致，其中 17 个目标位于全库候选范围外。 |
| `make check-agents` | 与第七阶段逐条核对 15 条固定响应，排除耗时和原始执行记录后完全一致。严格成功数为 tools 4/5、planned 5/5、legacy 4/5。 |
| `make check-memory` | 100、500 轮重开后分别有 200、1,000 条消息，保留全部 20 条事实，首条可召回。上下文峰值 1,010/1,024。 |
| `make check-vectors` | 10 次查询中 FAISS 和 BM25 各加载一次。新增 1 篇只编码 1 个片段，真实 BGE-M3 增量与全量重建向量最大绝对误差为 0。 |
| `make check-browser` | 空闲 4.2 秒无 API 请求。100 页 PDF 首尾各渲染两页，通过草稿隔离、引用与笔记、断线恢复、取消及回滚检查。 |
| `make check-migration` | 旧程序在空目录生成 4 轮会话。注入中断后仍可按旧版打开。再从 0 升至 2，重开并续聊后有 10 条消息、5 条执行记录，完整性检查无异常。旧程序另行打开停服备份通过。 |

迁移同时检查原始任务、公开展示、档案、论文、笔记、会话和记忆。旧引用新增论文级精度标识，数据库原始任务行保持一致。复现方法和实际回退步骤见[开发指南](development.md#3-旧工作区演练和实际回退)。

### 2. 长会话压缩

运行 `make check-compression`。脚本校验 6 组公开对话的来源，每组共 16 轮，包含 13 轮写入和 3 个探针。四组共 384 轮，每轮序列化后恢复。探针只检查本轮实际可见的上下文，要求原文、论文和段落同时匹配，并排除近期消息泄漏。

| 条件 | 全部目标均可见 | 六组对话末轮记忆估算合计 | 高于 512 的轮次 |
|---|---:|---:|---:|
| 关闭记忆 | 0/18 | 0 | 0/96 |
| 开启记忆 | 18/18 | 7,824 | 72/96 |
| 仅规则 | 18/18 | 7,824 | 72/96 |
| 规则和固定压缩候选 | 18/18 | 6,255 | 71/96 |

[离线压缩脚本](../eval/compression_regression.py)只去掉输入中的重复书名、合并同一论文的原句。逐字核对内容后由正式压缩器校验来源、体积与覆盖，54 次应用中有 18 次涉及既有摘要。末轮估算合计减少约 20.1%。512 是触发阈值，保护近期事实和保留来源会限制压缩幅度。该检查无法评价模型改写语义的准确性。`eval.run_long_memory --suite both --dry-run` 另列 768 轮和 144 次探针判断的计划，本次未执行这批付费长对话。

### 3. 使用历史记录对照正式 Agent

[条件回放](../eval/replay_agent.py)要求已有的 220 轮受控证据实验归档，包含 `manifest.json`、`fixture.json` 和 `optimized` 下的逐轮结果。归档未随源码分发。先校验归档摘要，将 E 集 70 题按来源 ID 和原问题匹配。每个版本独立启动正式工具循环，在 CPU 上预热后计时。模型传输由归档的范围判断、意图和固定的一次搜索替代。检索只使用问题、历史和解析结果，不能把标注段落传给搜索器。

只有工具实际返回的全部被引段落与归档中的论文、段落 ID 和正文一致时才能沿用草稿与核验输出。原草稿来自受控证据实验。此处可以观察检索和接口行为，无法推断自由取证或模型回答质量。

| 观测 | 原版 | 第七阶段 | 第八阶段 |
|---|---:|---:|---:|
| 70 题中进入搜索 | 47 | 47 | 47 |
| 有标注段落的题至少命中一段 | 28/43 | 27/43 | 27/43 |
| 有标注段落的题全部命中 | 22/43 | 21/43 | 21/43 |
| 能复用的草稿 | 11 | 10 | 10 |
| 缺少对应证据 / 无可用草稿 | 28 / 2 | 29 / 2 | 29 / 2 |
| 模拟调用 / 估算输入 token | 233 / 352,139 | 231 / 348,931 | 231 / 348,931 |

第八阶段另外有 23 题未搜索，6 题沿用原有拒答。缺证据和无草稿合计 31 题，不能作为正确拒答。第七、八阶段逐题输出、工具候选、调用序列及输入估算一致，比较时只排除计时。原版到第八阶段有 8 题的前五段发生变化。固定查询下 E-028 的目标从第 5 移至第 6。在第二阶段已复现，限定论文后再召回使重排候选从 24 增至 28，另一片段的融合名次从第 10 升至第 5。保留限定范围逻辑和原始阈值。真实模型使用不同查询，见下一节。

以下命令使用本地受信任的源码和已有归档。请在第八阶段目录执行。每次使用新输出目录，避免覆盖历史。用 `2d1b5dd` 作为对照时需移除 `--require-identical`，逐项查看预期内外的变化。

```bash
source .venvs/paperagent/bin/activate
root=$(mktemp -d)
mkdir "$root/stage7"
git archive 70b2598 | tar -x -C "$root/stage7"
archive=eval/results/token-harness-final-20261117
make replay-agent SOURCE_ROOT="$root/stage7" RECORDINGS="$archive" OUTPUT_DIR="$root/before"
make replay-agent RECORDINGS="$archive" OUTPUT_DIR="$root/after"
python -B -m eval.compare_release "$root/before" "$root/after" --recordings "$archive" --require-identical
```

### 4. DeepSeek 六题在线对照

**首测**用 `2d1b5dd` 和清理后的 `e993db6`。两个版本顺次运行相同的公开题和历史，每题新建会话，使用 `deepseek-flash`，温度 0，关闭思考与联网检索，单次输出上限 4,096，SDK 自动重试为 0。每版最多 30 次 HTTP 请求，总额度 60 次。预热检索器后从问答调用开始计时，含模型网络等待。P95 使用最近秩，在 6 题中等于最大值。

| 首测口径 | 原版 | 第八阶段修复前 |
|---|---:|---:|
| 严格通过 | 4/6 | 3/6 |
| 有效执行 / 执行失败 | 5 / 1 | 4 / 2 |
| 进入事实审查且通过 | 2/2 | 1/1 |
| 预期回答中正常执行后误拒 | 0/3 | 0/3 |
| 预期拒答中错误回答 | 0/2 | 0/2 |
| 实际请求 | 25 | 23 |
| API 输入 / 输出 token | 53,187 / 5,177 | 42,673 / 4,040 |
| P50 / P95 秒 | 16.19 / 28.08 | 14.79 / 24.60 |

严格通过要求执行状态、意图、检索、动作和引用全部正确。核验由模型执行。两版在 E-030 澄清、E-008 越界拒答、E-003 缺证据拒答上均通过。E-029 都生成了经审查的比较，但缺少指定的 AgentBoard 摘要段落，仍按未通过处理。E-001 两版都发生决策解析错误，E-028 在第八阶段首测也遇到相同错误。三次失败均计入严格分母。提前终止会省去生成和核验，不能据此认定成本或延迟改善。

**复测**使用剩余 12 次请求，单独保留记录。E-028 完整重跑 7 次请求。E-001 复用该题首测的范围判断和意图解析，实际取证、生成和核验使用 5 次新请求。两次均观察到模型在完整回答中给出 `missing_information: null`。两题都通过引用与论断检查。两版在线 E-028 实际都在第 2 位拿到目标片段。修复只允许有本轮证据的完整回答省略缺失项或传入空值、空数组。部分回答和拒答必须说明缺口。复测不回填首测，修复后没有再跑整组六题。

共核对 60 条请求收据，API 报告输入与输出合计 131,018 token。未取得账单或缓存分项价格，未推算金额。样本有意覆盖边界场景，不能据此估计总体准确率或性能变化。

[在线样本脚本](../eval/provider_sample.py)只接受固定校验值的公开题集、论文元数据和正文。它不会随 `make` 的离线检查执行。**下面的脚本会产生新费用**。两次运行需要重新安排预算。使用受信任的源码目录，密钥留在本地 `.env`，各次的 `--max-requests` 按独立运行扣减。比较命令只读，不请求模型。

```bash
run=$(mktemp -d)
mkdir "$run/old"
git archive 2d1b5dd | tar -x -C "$run/old"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -I -B eval/provider_sample.py --source-root "$run/old" --corpus-dir corpus --cache-dir .cache/models --env-file .env --max-requests 30 --output-dir "$run/before"
python -I -B eval/provider_sample.py --source-root . --corpus-dir corpus --cache-dir .cache/models --env-file .env --max-requests 30 --output-dir "$run/after"
python -B -m eval.compare_release "$run/before" "$run/after" --provider
```

## 1. 检查环境和问答流程

在项目根目录激活虚拟环境，然后运行：

```bash
python -m pip install -r requirements-dev.txt
make check
```

只检查网页相关功能：`python -m pytest tests/test_web.py -q`。这组测试使用离线模型响应，覆盖会话恢复、原文导入、索引切换、引用渲染和请求校验，不调用付费 API。后端使用 [FastAPI](https://fastapi.tiangolo.com/)，复用 `ResearchPipeline`；新增前端时也可以直接调用 `/api/` 下的接口，接口定义见 `/openapi.json`。写入请求需要 `X-PaperAgent: workspace` 请求头。

检查多轮证据追问：

```bash
python -m pytest tests/test_conversation_evidence.py -q
python -m eval.run_conversation_checks --dry-run
python -m eval.run_conversation_checks --model deepseek-flash
```

第一条使用离线合成场景。最后一条使用两篇虚构论文、合成历史、真实检索模型和 API，检查引用追问、跨话题追问、错误旧结论纠正和证据不足。它不会读取你的会话或论文库，会消耗 API 额度；失败时返回非零退出码，详细记录保存在 `eval/results/conversation-checks/`。可用 `--case partial` 只重跑一个场景。

以下评测使用项目提供的示例论文。先按 [README](../README.md) 中的“示例论文与终端”准备模型和索引，再校验数据：

```bash
python -m eval.validate_datasets
python -m eval.long_memory_data --validate-only
```

运行完整问答评测：

```bash
python -m eval.run_rebuild --suite all --device cpu --output-dir eval/results/my-run
```

只测意图分类、Query 改写和边界判断：

```bash
python -m eval.run_rebuild --suite components --workers 3 --device cpu --output-dir eval/results/my-components
```

## 2. 检索与重排序

按顺序运行以下三组命令，后一步读取前一步的结果。先对比 BM25 使用原查询和英文查询的效果：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false python -m eval.compare_sparse_queries --output-dir eval/results/my-sparse-query-run --device cpu
```

使用记录中的同一批中英文查询，评估在语义检索上加入关键词检索的效果：

```bash
python -m eval.compare_hybrid_fusion --source eval/results/my-sparse-query-run --output-dir eval/results/my-fusion-run --device cpu
```

这条命令不调用大模型 API。脚本按论文划分调参和验证问题，保存参数选择记录，并加入 40 候选的纯稠密对照。结果中的 `development` 和 `validation` 分别对应参与、未参与本轮参数选择的问题。

重排序补测允许同一问题有多个正确段落。第一条命令用 DeepSeek 给候选段落分级，按批保存，重复运行可以接着上次进度继续。`--budget-yuan` 限制此目录内有费用记录的累计调用，按高峰且缓存未命中的价格估算。后两条命令在本地计算模型分数和指标。

```bash
python -m eval.compare_reranking label --source eval/results/my-fusion-run --output-dir eval/results/my-rerank-run --budget-yuan 20
python -m eval.compare_reranking score --source eval/results/my-fusion-run --output-dir eval/results/my-rerank-run
python -m eval.compare_reranking report --source eval/results/my-fusion-run --output-dir eval/results/my-rerank-run
```

## 3. 长对话记忆

先检查计划，再跑一组对话：

```bash
python -m eval.run_long_memory --dry-run
python -m eval.run_long_memory --suite replay --model deepseek-flash --conversation-limit 1 --output-dir eval/results/long-memory-pilot
```

运行全部对话时去掉 `--conversation-limit 1`；测试完整问答流程时将 `--suite replay` 改为 `--suite e2e`。记忆分组和结果文件的读法见[记忆设计与评测](memory.md)。

## 4. 平均 Token 开销

比较基线和当前代码：

```bash
python -m eval.run_token_efficiency prepare --suite full --baseline-ref 00c7a60 --model deepseek-flash --output-dir eval/results/token-comparison
python -m eval.run_token_efficiency run --workers 3 --output-dir eval/results/token-comparison
python -m eval.run_token_efficiency judge --judge-model deepseek-v4-pro --workers 3 --output-dir eval/results/token-comparison
python -m eval.run_token_efficiency summarize --output-dir eval/results/token-comparison
```

`--baseline-ref` 指定修改前的 Git 提交；上面的提交是本次 Token 优化的基线。`prepare` 保存旧代码、当前代码和相同的测试输入；`run` 分别运行两版；`judge` 使用独立模型对照参考答案评分；`summarize` 生成 `summary.json`。评分模型可通过 `--judge-model` 更换。

`full` 测试集包含 120 轮主对话、96 轮长对话、3 轮概念问答和 1 轮文献筛选，共 220 轮；两版合计执行 440 轮问答。原有的 70 轮端到端集选自主对话集，报告中单列结果，不重复计数。先检查能否跑通时，将 `--suite full` 改成 `--suite pilot`，只运行 24 轮。

两版使用相同的论文片段，测试的是问答链路的 API 开销。每轮用量包含所有阶段的输入、输出、格式修复、证据复核和记忆压缩；平均值按全部用例计算，失败的回答也计入。评分模型的用量另列。报告按主对话、长对话、辅助用例分别列出 Token 和质量结果，并列出哪些题目变好或变差。`--workers 3` 同时处理三组独立对话，同一对话内仍按顺序提问。

运行中断后可以使用同一命令继续；余额不足等 API 中断前的用量会单列保留。更换代码或数据后请用新目录。用量以 API 返回值为准，缺失时停止计数，不按零计算。这里比较 Token 数；费用还取决于输入、输出单价和缓存折扣。

数据校验、离线测试、本地检索评分和报告汇总均在本机完成。调用模型回答、标注或评分的步骤会消耗 API 额度。结果保存在各自的 `--output-dir` 中；中断后用相同命令继续，修改代码、数据或配置后使用新目录。

## 5. 如何解读本次结果

检索集共 100 题，按论文划分开发集和验证集，各含 10 篇论文、50 题。下表只列验证集。计算 Recall@5 时，每题用前五名里相关段落的数量除以该题整个标注候选池里的相关段落数量，再取平均。DeepSeek V4 Pro 标为“部分支持”或“直接回答”的段落都计入。

| 方法 | 段落 Recall@5 | nDCG@5 | 前五名命中原标注段落 |
| --- | ---: | ---: | ---: |
| 纯稠密召回 | 30.20% | 0.5656 | 56% |
| 混合召回 | 34.94% | 0.5815 | 60% |
| 纯稠密召回＋重排序 | 38.78% | 0.6916 | 76% |
| 混合召回＋重排序 | 39.98% | 0.6994 | 74% |

平均每题有 11.18 段标为相关。40/50 题有超过五段相关证据，因此即使从整个标注池里任选最好的五段，平均覆盖率上限也是 57.07%。限制到实际混合召回候选后，理想排序上限为 52.64%。从这个上限到实测值还差 12.66 个百分点。例如 LongBench 的记忆与上下文理解问题中，说明“去掉上下文，仅给问题，再比较得分”的段落，重排序模型单独打分列第 3，混合召回初排列第 30，等权合并后降至第 9。同期有一段只介绍测试文本长度分布，初排列第 1，合并后仍列第 2。按论文整组重采样（10,000 次，种子 42），39.98% 的描述性 95% 区间约为 33.8%～46.8%。

公开结果也受每题标注数量影响。E5-base-v2 在 SciFact（300 题、平均 1.1 篇相关文档）的 Recall@5 为 79.49%，在 NFCorpus（323 题、平均 38.2 篇）为 13.17%。两个公开任务按文档计数，本项目按论文内的段落计数。[E5 模型卡](https://huggingface.co/intfloat/e5-base-v2/blob/main/README.md?code=true) · [BEIR 数据集统计](https://github.com/beir-cellar/beir/wiki/Datasets-available)

问答用量对照覆盖 38 组对话、220 轮，两版使用相同证据。平均每轮输入和输出合计从 15,259 Token 降至 10,164 Token，通过质量与依据检查的轮次从 196 增至 203。在应当作答的 182 轮里，误拒从 10 轮增至 17 轮。

## 第九阶段证据评测

### 1. 怎样读分数

| 指标 | 每题通过条件 |
|---|---|
| `hit@5` | 前五条中有任一标注段落 ID，延续第一阶段口径 |
| `chunk_all@5` | 包含全部标注段落 ID |
| `paper_all@5` | 覆盖全部目标论文 |
| `quote_all@5` | 每个目标均有同篇的一个段落包含完整标注引文，允许重叠切块，不跨段拼接 |
| `all_supported` | 每条参考结论都得到同篇证据的语义支持，并且模型给出的所有引文可逐字定位 |

原文比较基于已索引的规范化正文，区分大小写。预测的 `sources` 保存首次命中的排名、段落、起止字符位置。`quote_hit` 表示任一目标命中，`quote_fraction` 对每题的目标覆盖比例取平均。指标在 1、5、10 三个截点分别报告，`_all_requested` 以全体请求为分母，未标注、失败、跳过仍计入分母。没有可评样本时条件指标为 null。

语义判定针对检索证据能否支持参考结论。它没有检查正式 Agent 的最终回答，也不替代已有的引用审核。评测给裁判提供问题、独立结论和对应论文在前五名中的片段。片段按 ID 的摘要排序，不提供段落标识、排名、检索策略或标注引文。允许同篇多段共同支持，数值、限定条件和比较必须完整。模型可给出支持、矛盾或证据不足。引用越界、虚构原文、遗漏子项或格式错误均算失败。单模型判定尚未经人工校准，与原文覆盖分开报告。

### 2. 复算流程

使用锁定依赖、CPU 和已有模型缓存。先按[检索排名复核](#2-检索排名复核)生成 `eval/results/cpu-run-01`。`make baseline` 保留第一阶段逐题校验，同时用 [v1 基线](../eval/baselines/evidence_v1.json)核对前十名摘要并从正文逐项重算证据位置和汇总。复核旧版缺少来源字段的结果仍可用 `make verify-baseline`。

[H 题集](../eval/holdout_v1/README.md)与主语料隔离。先核对版本、题目和论文分离，再准备到一个新目录。若 PDF 已在本地，去掉 `--download`。版本、PDF、分段结果和证据区间须全部通过校验。仅 `prepare --download` 会访问 arXiv。

```bash
python -m eval.holdout validate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m eval.holdout prepare --sources eval/results/sources --download \
  --corpus-dir eval/results/h-corpus --cache-dir .cache/models
make check-holdout HOLDOUT_DIR=eval/results/h-corpus OUTPUT_DIR=eval/results/h-01
python -m eval.verify_evidence --suite holdout --corpus-dir eval/results/h-corpus \
  --predictions eval/results/h-01
```

### 3. 可选语义判定

默认离线，读取已有目录的原始收据，重新构造问题、校验输入指纹并复算判定。新增在线判定需在以下命令后追加 `--online --max-requests 28`，使用新收据目录和本地 DeepSeek 密钥。R 改为 `--suite R --corpus-dir corpus` 并提供对应的排名、独立收据目录和 100 次预算。每题最多一次请求，禁用自动重试和重定向。仅允许固定公开题集和已校验正文，在线请求前先写序号。首测不覆盖。出现失败或跳过时依然输出分母，进程返回非零，方便检查失败样本。

```bash
python -m eval.judge_evidence --suite holdout --corpus-dir eval/results/h-corpus \
  --predictions eval/results/h-01 --receipts eval/results/h-judge-01
```

### 4. v1 首轮结果

| 题集 | 题数 | 前五段含任一目标 ID | ID 齐全 | 原文齐全 | 语义完整支持 | 判定有效 |
|---|---:|---:|---:|---:|---:|---:|
| 开发 R | 100 | 65 | 65 | 69 | 86 | 99 |
| 留出 H | 28 | 18 | 15 | 15 | 17 | 28 |

固定 `hybrid_rerank`。R 的四次额外原文命中为 R-002、R-032、R-047、R-060。另有 17 道题缺少标注引文但其他片段得到语义支持。R-010 的裁判引文无法逐字定位，计作失败。H 的 32 条参考结论中 21 条得到支持。两组共 128 次请求，计量 193,223 token。以上仅用于同集比较，不能推断真实问答准确率。

## 第十阶段检索对照

### 1. 排序规则

`evidence_rerank` 是可选重排模式。入口为网页和终端的 `--ranking evidence_rerank`，或在程序中调用 `HybridSearcher.search(query, mode="evidence_rerank")`。默认保持 `hybrid_rerank`。新策略只处理工具取证和计划取证中的混合重排请求，显式的 `dense`、`hybrid` 和单段阅读不变。工具轨迹中的 `applied_mode` 记录实际采用的排序。旧的逐阶段反思流程未接入此选项。

1. 原始问题用于向量召回和跨编码器，已有英文改写只用于 BM25。一般各取 20 条。若中文问题没有英文改写，且前五个可用向量结果的正文都含拉丁字母、不含汉字，将一半关键词名额转给向量，默认变为 30 加 10。用一次向量查询多取候选，未满足条件就截回原配额。RRF 常数维持 5，去重后至多重排 40 条。实际候选数可变，不能据此假定耗时相同。
2. 按名次加权，初排占 20%，跨编码器占 80%，两项都使用 `1 / (5 + 名次)`。原策略各占一半。特定信息检索按融合分排列。
3. 当问题询问概述或贡献，且没有明确的比较、实验结果或局限要求时，摘要、引言和结论的融合分乘以 1.25。在首条结果所属论文的已有候选中，将最早的摘要段保留在前两位。原始跨编码器分留在 `rerank_score`。不会从索引补入未排序的段落。
4. 比较问题若明确给出多个论文 ID，且返回条数足够，则优先为每个有候选的目标各预留一个位置，再按原顺序填满。论文名未解析、候选缺失或名额不足时，不会扩大检索范围或虚构证据。

### 2. 同条件验证

固定相同的 CPU 模型、语料、候选预算和原始问题。R 与 H 均不额外传入翻译。基线目录沿用第九阶段 `make baseline` 和 `make check-holdout` 的结果。只在开发集选方案，确认后再对 H 执行一次 `score`。运行记录绑定排序源文件摘要、题集摘要、前十名摘要和索引配置。输出目录需为新目录。

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m eval.ranking_quality score --suite R --corpus-dir corpus \
  --baseline eval/results/cpu-run-01 --candidate eval/results/new-r --cache-dir .cache/models
python -m eval.ranking_quality score --suite holdout --corpus-dir eval/results/h-corpus \
  --baseline eval/results/h-01 --candidate eval/results/new-h --cache-dir .cache/models \
  --development eval/results/new-r
```

把 `score` 改为 `verify` 可离线复核，保留其他参数。在第九阶段的语义判定命令中为新目录指定 `--mode evidence_rerank`，收据也要单独保存。在 `verify` 后加 `--judges 旧收据目录 新收据目录` 会验证两组收据、列出逐题增减，并分别给出全请求和双方都有有效判定的对照。原文核验独立于语义评审。

正式 Agent 对照使用第八阶段的 70 题公开记录。以下命令需要本地已有包含 `manifest.json`、`fixture.json` 和 `optimized/` 的回放归档，按实际位置设置 `RECORDINGS`。两次运行保持相同的语料路径、缓存和原始记录。比较会核对各文件、工具协议和调用路径。旧草稿可能因候选变化而无法回放，只用有标注的 43 题统计工具是否召回指定段落。

```bash
RECORDINGS=eval/results/token-harness-final-20261117
make replay-agent RECORDINGS="$RECORDINGS" OUTPUT_DIR=eval/results/default-replay
python -m eval.ranking_replay --corpus-dir corpus --cache-dir .cache/models \
  --recordings "$RECORDINGS" --baseline eval/results/default-replay \
  --output-dir eval/results/new-replay
```

### 3. 在线小样本

沿用第八阶段固定的 6 道公开题。下面两次 `provider_sample.py` **会产生费用**，每组最多 30 次请求。保留首测记录，比较时只有排名模式可以不同。普通的 `--provider` 仍要求所有设置相同。样本量小，模型输出也有波动，不能把单轮差值当作线上准确率变化。

```bash
for mode in hybrid_rerank evidence_rerank
do
  python -I -B eval/provider_sample.py --source-root . --corpus-dir corpus \
    --cache-dir .cache/models --env-file .env --max-requests 30 --ranking "$mode" \
    --output-dir "eval/results/online-$mode" || break
done
python -m eval.compare_release eval/results/online-hybrid_rerank \
  eval/results/online-evidence_rerank --provider-ranking
```

### 4. 首轮对照与局限

R 的候选配额只在开发集比较，分母固定为 100。开发时对同一批真实向量、BM25 和跨编码器分数重排，然后对选定方案独立跑完整检索。优化目标为前五名至少命中一个指定段落达到 80/100，同时检查原文和语义支持。下表以原始中文问题直接检索。

| 方案 | 含目标的候选集 | ID 命中@5 | 完整原文@5 |
|---|---:|---:|---:|
| 原版 20 加 20，等权融合 | 86 | 65 | 69 |
| 20 加 20，降低初排权重 | 86 | 73 | 76 |
| 20 加 20，再加概述规则 | 86 | 78 | 81 |
| 30 加 10，保留概述规则 | 88 | 81 | 85 |
| 40 加 0，保留概述规则 | 89 | 81 | 85 |

后两种方案的前五名指标相同，选择 30 加 10 以保留关键词通道。每题平均重排 32.21 段，高于原版的 28.8 段，低于仅用向量召回时的 40 段。开发集在前五名新增 17 次指定段落命中，失去 1 次。完整原文新增 16 题，原有命中全部保留。询问论文贡献的 20 题中，指定段落命中从 13 题增至 18 题，其余 80 题从 52 题增至 63 题。

另一条诊断复用了 2026 年 11 月 17 日的 R 英文改写和跨编码器存档。用完全相同的中英双语候选，原排序、只把重排改回原问题、再降低初排权重、再加入概述规则的前五名 ID 命中依次为 76、78、80、85 题。这是历史分数回算，和上表的单语检索条件不同。正式工具链正常提供英文改写，通常不会触发 30 加 10 的名额调整。

| 首测口径 | 原策略 | 新策略 |
|---|---:|---:|
| R 指定段落排在首位 | 30/100 | 42/100 |
| R 前五名命中指定段落 | 65/100 | 81/100 |
| R 前五名原文齐全 | 69/100 | 85/100 |
| R 完整语义支持 | 86/100 | 91/100 |
| R 双方判定均有效的子集 | 84/97 | 90/97 |
| H 目标论文齐全 | 27/28 | 26/28 |
| H 任一指定段落命中 | 18/28 | 23/28 |
| H 指定段落齐全 | 15/28 | 20/28 |
| H 原文齐全 | 15/28 | 20/28 |
| H 语义完整支持 | 17/28 | 21/28 |
| E 回放命中任一指定段落 | 27/43 | 30/43 |
| E 回放命中全部指定段落 | 21/43 | 25/43 |
| 真实问答严格通过 | 5/6 | 5/6 |

H 仅在方案固定后对新策略运行一次。两组各有 28 份有效判定，逐结论支持从 21/32 增至 24/32。完整原文新增 5 题，全是单篇题。双论文题中，两组前五名原文齐全均为 0/4，语义完整支持从 0/4 到 1/4，新增 H-026。题中没有额外传入目标论文 ID，未触发指定多篇论文的保留逻辑。H-025 的 RAG 标注段从第 4 位降到第 6 位。H-027 的 Fusion-in-Decoder 首段从第 3 位降到第 9 位，导致前五名论文齐全从 27/28 降至 26/28。H 只有 8 篇论文，且同篇多题，结果只能说明这批样本的表现。

开发集沿用同一裁判和规则。旧策略的 R-010 引文无法定位，新策略的 R-014 证据数量不合规、R-037 引文无法定位。三次均计入分母并按未通过处理。R-014、R-037 实际送审文本在新旧条件下各自相同。R-039 两版都命中同一段原文，裁判对正文 43% 是否可支持参考答案 42.7% 的判断不同。语义结果有模型波动，需人工校准。以上题目保留原始首测。

E 的 70 题受控回放中，有 43 题带目标段落。找齐全部段落新增 7 题，丢失 3 题，涉及 Self-RAG 的 E-011、E-059 以及 SWE-bench 的 E-056。两道 Self-RAG 题有相同的追问文本。真实问答首测时，旧策略 E-029 缺少指定段落，新策略找回两篇目标论文的段落后在取证决策调用遇到连接错误，降级拒答。新策略单独复测该题通过，不回填。两组共 54 次请求，复测 6 次，其中首测有一次没有 token 计量。保留旧策略为默认值。
