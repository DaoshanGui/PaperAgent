# PaperAgent

PaperAgent 帮你阅读本地科研论文。你可以用中文提问、比较两篇论文，或接着上一轮问“它有什么局限？”。程序会搜索论文中的相关段落，再给出带来源引用的回答。

项目提供 20 篇 Agent / LLM 论文的下载清单，也支持导入自己的 PDF、Markdown 和 TXT 文件。

## 1. 准备环境

下面以 **macOS / Linux、Python 3.11、DeepSeek API** 为例。所有终端命令都在项目根目录运行，也就是能看到 `nano_claude.py` 的目录。

先检查 Python：

```bash
python3.11 --version
```

看到 `Python 3.11.x` 后，创建并启用项目环境，再安装依赖：

```bash
python3.11 -m venv --prompt paperagent .venvs/paperagent
source .venvs/paperagent/bin/activate
python -m pip install -r requirements.txt
```

如果提示找不到 `python3.11`，先安装 Python 3.11。以后每次重新打开终端，都先进入项目目录，再运行上面的 `source` 命令。

首次使用会下载论文和检索模型，需要联网，并留出数 GB 磁盘空间。论文检索在本机运行；理解问题、生成答案和语义压缩通过模型 API 完成，会消耗 API 额度。

## 2. 填写 API 密钥

首次配置时复制示例文件：

```bash
cp .env.example .env
```

用编辑器打开 `.env`，把密钥填在等号后面：

```dotenv
DEEPSEEK_API_KEY=你的密钥
NANOCC_MODEL_CACHE_DIR=.cache/models
```

已有 `.env` 就直接编辑，不用再复制。`.env` 已被 Git 忽略。

本文启动命令显式使用 `--model deepseek-flash`，与这里填写的 DeepSeek 密钥配套。

## 3. 下载示例论文，建立索引

依次运行：

```bash
python -m corpus.acquire_selected
python -m corpus.build_index --cache-dir .cache/models --device cpu --batch-size 8
```

第一条命令下载[清单中的 20 篇论文](corpus/selected_papers.md)，并提取正文。第二条把正文切成段落，建立供搜索使用的索引。论文保存在 `corpus/papers/`，索引保存在 `corpus/`，模型下载到 `.cache/models/`。

首次构建需要等待模型下载和全文处理。完成后，终端输出中会出现 `"status": "ok"`。CPU 可以运行；Apple Silicon 用户可将 `--device cpu` 改为 `--device mps`，已配置 CUDA 的用户可改为 `--device cuda`。

## 4. 开始提问

启动交互式问答：

```bash
python nano_claude.py --model deepseek-flash
```

进入后，先输入 `/corpus`。看到 `"status": "ready"` 和 `"index_ready": true`，就可以提问：

```text
Self-RAG 的核心贡献是什么？
它与 Reflexion 有什么区别？
这两种方法分别在什么任务上做了实验？
```

程序会显示回答和来源引用。没有找到足够证据时，会再次搜索；仍不足时会说明无法回答。想查看这一轮具体搜了什么、用了哪些段落，可以输入 `/trace`。

只问一个问题，也可以直接运行：

```bash
python nano_claude.py --model deepseek-flash -p "Self-RAG 的核心贡献是什么？"
```

## 5. 保存对话和查看记忆

下列命令在问答界面内输入：

| 命令 | 用途 |
| --- | --- |
| `/corpus` | 查看论文数量和索引是否就绪 |
| `/trace` | 查看上一轮的检索、回答和耗时记录 |
| `/trace 2` | 查看第 2 轮记录 |
| `/memory` | 查看记住了什么，以及是否进行过压缩 |
| `/save reading.json` | 保存当前对话、记忆和执行记录 |
| `/load reading.json` | 恢复保存的对话，替换当前会话 |
| `/load` | 列出已保存的会话 |
| `/help` | 查看全部命令 |
| `/quit` | 退出 |

按上面的文件名保存时，会话放在 `~/.nano_claude/sessions/`。

默认开启记忆压缩。程序记录当前讨论的论文和带来源的结论；内容超过预算后，先去重，再让当前模型把较早内容整理成摘要。近期结论会保留，供接下来的追问使用。

需要切换模式时，输入 `/memory on` 保留记忆但关闭自动压缩，或输入 `/memory compressed` 恢复自动压缩。`/memory off` 会关闭并清空结构化记忆。

## 6. 使用自己的论文

把文件放在一个目录中，例如 `~/Documents/my-papers`，然后运行：

```bash
python -m corpus.build_index \
  --source "$HOME/Documents/my-papers" \
  --cache-dir .cache/models --device cpu --batch-size 8
```

将路径替换成你的文件夹。支持 PDF、Markdown、TXT 和 JSONL；这条命令会用该目录的内容替换当前检索索引。完成后重新启动问答，输入 `/corpus` 检查论文数量。

切回示例论文时，重新运行第 3 节的两条命令。

## 7. 遇到问题时

| 现象 | 处理方法 |
| --- | --- |
| 提示缺少 Python 模块 | 启用虚拟环境，再执行 `python -m pip install -r requirements.txt` |
| 提示缺少 API key | 检查根目录 `.env` 中的 `DEEPSEEK_API_KEY`，并使用本文带 `--model deepseek-flash` 的启动命令 |
| `/corpus` 显示 `missing`、`incomplete` 或 `stale` | 重新运行第 3 节的索引构建命令；自有论文则使用第 6 节命令 |
| 下载论文或模型失败 | 检查终端报错中的下载地址能否访问，恢复网络后重跑原命令 |
| 构建索引时内存不足 | 把 `--batch-size 8` 改为 `--batch-size 1` |
| 想知道为什么没有回答 | 输入 `/trace`，查看检索结果和证据检查记录 |

## 8. 想了解代码，从哪里看

一次问答分为七步：

| 步骤 | 做什么 | 代码中的名称 |
| --- | --- | --- |
| 1 | 判断问题能否处理，是否需要补充信息 | Guardrails |
| 2 | 把“它”等指代补全，整理成可搜索的问题 | NLU |
| 3 | 同时按语义和关键词搜索论文 | Retrieve |
| 4 | 将更相关的段落排到前面 | Rerank |
| 5 | 检查证据是否足够，决定是否再搜一次 | Reflect |
| 6 | 根据证据生成回答，检查结论与引用 | Generate |
| 7 | 更新当前讨论内容和历史记忆 | Memory |

语义搜索使用 BGE-M3 和 FAISS；关键词搜索使用 BM25。面对英文论文，程序会为 BM25 生成英文查询。两路结果经 RRF 合并，再由 Cross-Encoder 重排序。

| 路径 | 内容 |
| --- | --- |
| `nano_claude.py` | 程序入口和交互命令 |
| `pipeline/` | 七步问答流程、记忆和执行记录 |
| `retrieval/` | 文本分块、搜索和重排序 |
| `corpus/` | 论文清单、下载和索引构建 |
| `eval/` | 评测数据与运行脚本 |
| `tests/` | 自动化测试 |
| `docs/` | 记忆说明、评测指南和实验结果 |

修改代码后，可运行自动化测试：

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

进一步阅读：[记忆如何工作](docs/memory.md)、[如何评测长对话记忆](docs/long-memory-evaluation.md)、[实验结果与复现命令](docs/experiments.md)。

## 9. 项目来源

本项目基于 [nano-cc](https://github.com/tyronnescott/nano-cc) 及其增强版本 [nano-claude-code](https://github.com/SafeRL-Lab/nano-claude-code)，增加了论文检索、多轮问答和会话记忆。保留的编码助手可通过 `--coding` 启动。
