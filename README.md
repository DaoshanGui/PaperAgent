# PaperAgent

面向本地科研论文库的多轮检索问答 Agent，基于 nano-cc 改造。支持追问中的指代消解、混合检索、证据检查、带引用回答和会话记忆，并记录每轮各阶段的输入、输出和耗时。

```text
用户问题 → Guardrails → NLU → Retrieve → Rerank → Reflect → Generate → Memory
                                                 ↓
                                          证据不足时重检或拒答
```

检索使用 BGE-M3 + FAISS、BM25、RRF 和 Cross-Encoder；默认上手示例使用 DeepSeek 的 OpenAI 兼容接口。附带 [20 篇 Agent / LLM 论文清单](corpus/selected_papers.md)及评测数据。

## 快速开始

以下命令在项目根目录运行，适用于 macOS / Linux，建议使用 Python 3.11。

### 1. 安装环境

```bash
python3.11 -m venv --prompt paperagent .venvs/paperagent
source .venvs/paperagent/bin/activate
python -m pip install -r requirements.txt
```

首次下载模型需要网络和数 GB 磁盘空间。`requirements.lock.txt` 保存本次实验环境的精确依赖版本，需要复现实验环境时可用它替代 `requirements.txt`。

### 2. 配置 API

```bash
cp .env.example .env
```

编辑 `.env`，填写自己的密钥；若已有 `.env`，直接编辑即可：

```dotenv
DEEPSEEK_API_KEY=你的密钥
NANOCC_MODEL_CACHE_DIR=.cache/models
```

`deepseek-flash` 使用 `https://api.deepseek.com`。真实问答和模型评测会产生 API 费用。`.env` 已被 Git 忽略。

### 3. 下载论文并建立索引

```bash
python -m corpus.acquire_selected
python -m corpus.build_index --cache-dir .cache/models --device cpu --batch-size 8
```

脚本按固定清单下载全文并提取文本，然后生成分块、FAISS 和 BM25 索引。首次执行较慢；已下载的论文和有效索引会复用。Apple Silicon 可将 `cpu` 改为 `mps`，有 CUDA 的环境可改为 `cuda`。

论文全文、模型权重和索引不随 Git 仓库分发，通过脚本在本地生成。论文的版权和使用条件以原发布方为准。

### 4. 开始问答

```bash
# 交互式多轮对话
python nano_claude.py --model deepseek-flash

# 单次提问
python nano_claude.py --model deepseek-flash -p "Self-RAG 的核心贡献是什么？"
```

可继续追问“它与 Reflexion 有什么区别？”。交互模式中的常用命令：

| 命令 | 用途 |
| --- | --- |
| `/corpus` | 查看语料和索引状态 |
| `/trace` | 查看问答执行记录 |
| `/memory` | 查看会话记忆 |
| `/help` | 查看全部命令 |
| `/quit` | 退出 |

科研流水线在 NLU 中生成两个查询：`standalone_query` 用于稠密检索、重排序与回答，`sparse_query_en` 是同一问题的英文表达，仅用于 BM25。英文改写不得加入答案或推测，代码会检查英文形式、原有拉丁名称和数字是否保留；这些检查不替代语义核验。Reflect 请求二次检索时会同步生成新的英文查询，`/trace` 的 Retrieve 输入及每次检索记录会显示两路实际查询。英文问题保持原样，不额外改写；无模型离线回退和未提供英文查询的底层检索调用仍使用原查询。

英文查询随现有 NLU / Reflect 调用生成，不增加正常流水线的独立翻译调用。RRF 权重、候选数量及重排模型保持不变。

`/model`、`/config key=value` 修改的模型、API 与检索参数会在下一轮问答生效。`/save` 会保存消息、记忆和完整执行轨迹，`/load` 会替换当前会话及轨迹；旧版会话没有轨迹字段时，仅恢复其已有数据，不保留上一会话的轨迹。

记忆采用 `schema_version: 2`，`/memory` 中分为 `active`（当前任务）、`facts`（带来源的回答结论）和 `summary`（历史摘要）。旧会话在读取记忆时自动兼容转换。`compressed` 模式先做规则去重，仍超预算时复用当前模型 API 压缩较早事实及旧摘要；来源、覆盖与独立模型审查均通过且内容确实变短，才替换旧记录。每轮最多增加两次 API 调用，失败保留原记忆。`/memory` 展示预算、压缩效果、调用次数与 token 用量。字段说明、数据流和边界见 [记忆结构说明](docs/memory.md)。

生成答案先检查引用标识，再在 Generate 阶段内调用模型逐条审计论断是否受所引用证据支持。审计发现不支持、未覆盖全部事实、缺少引用或调用失败时，系统拒答；结果保存在 `/trace` 的 `grounding_validation` 中。正常回答增加一次模型调用，审计 JSON 无效时最多重试一次，因此耗时和费用会增加。这仍是模型审计，不能保证事实完全正确，也不替代人工复核；无模型的离线回退仅摘录证据，不进行语义审计。

## 测试与评测

长对话记忆评测新增 6 组 × 16 轮、18 个延迟探针，支持关闭记忆、不压缩、仅规则、规则加语义四组对照。先用 `.venvs/paperagent/bin/python -m eval.run_long_memory --dry-run` 离线检查计划；数据来源、真实 API 命令、费用口径及人工复核方法见 [长对话评测说明](docs/long-memory-evaluation.md)。

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q

# 索引建好后，校验附带的评测数据
python -m eval.validate_datasets

# 完整模型实验：组件、检索、Reflect 与记忆消融
python -m eval.run_rebuild --suite all --device cpu
```

针对中英文词项匹配问题的成对 R100 对照实验：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
python -m eval.compare_sparse_queries --output-dir eval/results/my-sparse-query-run --device cpu
```

该实验单独调用模型翻译 100 条固定查询并缓存结果，会产生 API 费用；不向翻译模型提供答案、标注块或论文正文。它比较原查询/英文查询 BM25、原始/英文混合检索，以及三种候选集经过相同重排器后的表现，包含“稠密加重排”基线。失败样本计为未命中。`queries.jsonl` 保存改写与 token 用量，`per_sample.jsonl` 保存逐题排名，`summary.json` 保存汇总；同配置可断点续跑。原 `eval.run_rebuild` 的 retrieval 组件保留原查询基线，英文改写对照使用上述独立命令。

完整实验会调用 API，逐项保存结果并支持断点续跑。输出位于 `eval/results/rebuild-20261019/`；独立重跑时使用 `--output-dir eval/results/my-run`。

断点续跑会核对代码、评测数据、模型与检索配置、依赖声明以及实际索引文件的指纹。上述内容改变，或目录中只有旧版无指纹结果时，必须指定新的 `--output-dir`；原始结果不会被覆盖。索引构建会在嵌入模型、固定版本或随机种子改变时重建，查询时也会拒绝加载不兼容的向量索引。

本次基线：意图准确率 **80.0%**，混合检索加重排序 Recall@5 **68.0%**，E70 端到端成功率 **57.1%**。数据为模型辅助生成、待人工复核的开发评测集，不代表独立泛化成绩。指标口径、消融结果与限制见 [实验说明](docs/experiments.md)。

以上为增加生成后证据审计前的历史基线；新版问答行为、延迟和 token 用量需要重新评测，不能直接沿用历史成绩。

## 目录

| 路径 | 内容 |
| --- | --- |
| `nano_claude.py` | 命令行入口，默认运行论文问答 |
| `pipeline/` | 七阶段编排、记忆和执行记录 |
| `retrieval/` | 分块、向量 / BM25 检索、融合与重排序 |
| `corpus/` | 论文清单、下载和索引构建 |
| `eval/` | 数据、指标、实验与标注复核工具 |
| `tests/` | 自动化测试及离线测试样例 |
| `docs/` | 最终实验说明和结果快照 |

## 项目来源

本项目沿用 [nano-cc](https://github.com/tyronnescott/nano-cc) 的 Agent Harness 思路及已有代码，保留模型接口、工具、权限、压缩与 CLI 能力，增加论文检索和七阶段问答流程。上游增强版本见 [nano-claude-code](https://github.com/SafeRL-Lab/nano-claude-code)。使用 `--coding` 可进入继承的编码 Agent 模式。
