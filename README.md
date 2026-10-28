# PaperAgent

PaperAgent 帮你阅读本地科研论文。你可以用中文提问、比较两篇论文，或接着上一轮问“它有什么局限？”。程序会搜索论文中的相关段落，再给出带来源引用的回答。

项目提供 20 篇 Agent / LLM 论文的下载清单，也支持导入自己的 PDF、Markdown 和 TXT 文件。

## 1. 准备环境

使用 Python 3.11 或更新版本和 DeepSeek API。按你的系统完成环境安装，再继续第 2 节。后续命令都在项目根目录运行，也就是能看到 `nano_claude.py` 的目录。

### 1.1 macOS / Linux

安装 Python 3.11 后，在项目目录执行：

```bash
python3.11 -m venv --prompt paperagent .venvs/paperagent
source .venvs/paperagent/bin/activate
python -m pip install -r requirements.txt
```

以后重新打开终端时，进入项目目录并运行 `source .venvs/paperagent/bin/activate`。

### 1.2 Windows（WSL）

Windows 下通过 WSL 的 Ubuntu 终端运行项目。以管理员身份打开 PowerShell，安装 Ubuntu：

```powershell
wsl --install -d Ubuntu-24.04
```

按提示重启电脑，打开 Ubuntu 并设置 Linux 用户名和密码。安装方式见 [微软 WSL 指南](https://learn.microsoft.com/en-us/windows/wsl/install)。

接下来在 **Ubuntu 终端**中安装 Python 和 Git，下载项目：

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip git
mkdir -p ~/projects
cd ~/projects
git clone https://github.com/1968097126/PaperAgent.git
cd PaperAgent
python3 -m venv --prompt paperagent .venvs/paperagent
source .venvs/paperagent/bin/activate
python -m pip install -r requirements.txt
```

继续执行第 2～4 节，所有命令都在这个 Ubuntu 终端中运行。可用 `nano .env` 编辑密钥：修改后按 `Ctrl+O`、回车保存，再按 `Ctrl+X` 退出。

下次启动时，在 Ubuntu 终端执行：

```bash
cd ~/projects/PaperAgent
source .venvs/paperagent/bin/activate
python nano_claude.py --model deepseek-flash
```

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

将路径替换成你的文件夹。Windows 的 `C:\Users\你的用户名\Documents\my-papers` 在 Ubuntu 中写作 `/mnt/c/Users/你的用户名/Documents/my-papers`。支持 PDF、Markdown、TXT 和 JSONL；这条命令会用该目录的内容替换当前检索索引。完成后重新启动问答，输入 `/corpus` 检查论文数量。

切回示例论文时，重新运行第 3 节的两条命令。

## 7. 遇到问题时

| 现象 | 处理方法 |
| --- | --- |
| `/corpus` 显示 `missing`、`incomplete` 或 `stale` | 重新运行第 3 节的索引构建命令；自有论文则使用第 6 节命令 |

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

| 路径 | 内容 |
| --- | --- |
| `nano_claude.py` | 程序入口和交互命令 |
| `pipeline/` | 七步问答流程、记忆和执行记录 |
| `retrieval/` | 文本分块、搜索和重排序 |
| `corpus/` | 论文清单、下载和索引构建 |
| `eval/` | 评测数据与运行脚本 |
| `tests/` | 自动化测试 |
| `docs/` | 记忆设计与评测说明 |

## 9. 运行测试与评测

自动化测试：

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

以下评测使用项目提供的示例论文。先完成第 2～3 节，再校验数据：

```bash
python -m eval.validate_datasets
python -m eval.long_memory_data --validate-only
```

运行完整问答评测：

```bash
python -m eval.run_rebuild --suite all --device cpu --output-dir eval/results/my-run
```

比较 BM25 使用原查询与英文查询的检索效果：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false python -m eval.compare_sparse_queries --output-dir eval/results/my-sparse-query-run --device cpu
```

长对话记忆评测先检查计划，再跑一组对话：

```bash
python -m eval.run_long_memory --dry-run
python -m eval.run_long_memory --suite replay --model deepseek-flash --conversation-limit 1 --output-dir eval/results/long-memory-pilot
```

运行全部对话时去掉 `--conversation-limit 1`；测试完整问答流程时将 `--suite replay` 改为 `--suite e2e`。记忆分组和结果文件的读法见[记忆设计与评测](docs/memory.md)。

数据校验和 `--dry-run` 不调用 API，其余评测会消耗 API 额度。结果保存在各自的 `--output-dir` 中；中断后用相同命令继续，修改代码、数据或配置后使用新目录。
