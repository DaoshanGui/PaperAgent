# PaperAgent

PaperAgent 帮你理解 LLM、RAG、Agent 的基础知识和相关论文。基础概念直接解释；具体论文的贡献、方法和实验结果会结合本地论文回答。你可以用中文提问、比较两篇论文，或接着上一轮问“它有什么局限？”。也可以问“库中除了 Self-RAG，还有哪些相关文章？”：程序会检查已索引论文的标题和简介，列出匹配文章；没有匹配时会直接说明查找结果。

项目提供本地网页工作台和终端两种入口。网页中可以保存会话、阅读论文原文、点击引用、查看回答过程，也可以导入自己的 PDF、Markdown 和 TXT 文件。项目另附 20 篇 Agent / LLM 论文的下载清单。

## 一键打开网页

先安装 Python 3.11 或更新版本。macOS 用户可直接双击项目中的 `start.command`；也可以在项目目录运行：

```bash
python3 start.py
```

Windows 的 WSL 用户在 Ubuntu 终端执行同一条命令，脚本会打开 Windows 默认浏览器。

首次运行会创建 `.venvs/paperagent`、安装依赖，并在没有配置密钥时提示输入 DeepSeek API Key（输入不显示）。密钥保存在项目 `.env` 中。随后启动服务，等待就绪后自动打开网页。后续启动会复用环境和配置；如果网页服务已经运行，则直接打开它。

保留启动时的终端窗口，按 `Ctrl+C` 停止服务。端口被其他程序占用时，可运行 `python3 start.py --port 8001`。首次安装依赖需要联网；脚本不会自动下载示例论文，可在网页中导入文档并更新索引，或按第 3 节准备示例论文。

下面是手动安装和启动方法。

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

### 4.1 网页工作台

输入框旁的开关提供两种模式，首次打开默认关闭联网：

1. **本地模式**：查找论文时只搜索本地论文库。要求“从网上找”时会提示开启联网，不会改成查本地。理解问题和生成回答仍使用你配置的模型 API。
2. **联网模式**：查找文献时搜索 [arXiv](https://info.arxiv.org/help/api/user-manual.html)，返回标题、摘要相关性说明、日期和来源链接。明确说“只查本地”时仍查本地；“网上和库里都找”会合并两路结果。普通概念解释和本地论文问答沿用原来的流程。

可以接着上文问“再从网上找两篇相关文献”。要自动入库，就问“从网上找两篇相关文献，下载并导入论文库”：程序会保存原始 PDF、更新检索索引，并逐篇说明结果。只说“找两篇”不会下载。已保存的 arXiv 论文不会重复下载；下载或索引失败会显示在导入结果中。

回答会边生成边显示。查找文献前会先说明准备执行的操作，随后实时显示检索、候选篇数、筛选、下载、入库和索引更新进度。引用核对时会显示当前状态，完成后可以点击引用查看原文。刷新页面会接续显示正在进行的任务。

当前联网来源是 arXiv，每次筛选最多 30 篇候选文章，按要求的篇数返回相关结果；未指定篇数时最多返回 5 篇，不足时会说明实际找到的数量。联网开关会记住上次选择，发送后的模式不会随之后的开关变化而改变。

终端可用 `python nano_claude.py --model deepseek-flash --online` 开启文献搜索；自动导入在网页工作台中使用。

回答中的引用序号可打开右侧原文侧栏并高亮匹配的依据。PDF 保留原始页面排版，支持选中文字和引用高亮；未匹配到原文时不会制造高亮。左上角 ☰ 可收起会话栏；点击“放大阅读”展开阅读区，选中原文后点“选中文字后提问”，可以修改问题再发送。

会话上方显示累计 API Token 用量和续问上下文估算。每条回答下方可展开本轮用量，查看输入、输出、模型调用次数、单次最长输入，以及每次调用的明细。理解问题、生成回答、复核和记忆压缩所用的模型请求都会计入。

“续问上下文”按最近 6 条消息和会话记忆估算；实际请求还会加入新问题、阶段提示词和论文依据，因此会与“单次最长输入”不同。API 未返回用量时显示“未返回”，旧会话缺少明细时保留原有累计记录。


完成环境安装和 API 配置后，运行：

```bash
python -m web --model deepseek-flash
```

在浏览器打开 [http://127.0.0.1:8000](http://127.0.0.1:8000)。终端需要保持运行，退出时按 `Ctrl + C`。更新过项目的用户先重新运行 `python -m pip install -r requirements.txt` 安装新增依赖。

1. 在“问答空间”输入问题。回答支持加粗、列表、表格和代码块，可以继续追问。
2. 点击回答中的 `[1]` 或末尾的参考文献，打开原始论文。能在 PDF 中匹配到引用文字时，会提供对应页码；否则打开全文。
3. 展开回答下方的“查看回答过程”，查看问题改写、相关论文、补充检索、证据缺口和各步耗时。
4. 点击“新建会话”开始新的话题。会话和记忆自动保存在本地，刷新网页或重启服务后仍可继续。右上方可以删除当前会话。

论文问答需要先完成第 3 节，或在网页导入自己的文档并更新索引；“RAG 是什么”这类基础概念题只需要 API 密钥。

网页数据保存在项目的 `.paperagent/` 中，包括会话数据库、论文原件和网页使用的索引，已加入 Git 忽略。第一次启动时会复制当前语料库的原件。网页导入和索引更新不会覆盖终端使用的 `corpus/`。

需要更换端口或数据目录时：

```bash
python -m web --model deepseek-flash --port 8001 --data-dir .paperagent
```

第一版面向本机单人使用，服务只监听 `127.0.0.1`。网页不需要 Node.js 或额外的前端构建命令。

### 4.2 终端问答

也可以继续使用终端：

```bash
python nano_claude.py --model deepseek-flash
```

进入后，先输入 `/corpus`。看到 `"status": "ready"` 和 `"index_ready": true`，就可以提问：

```text
Self-RAG 的核心贡献是什么？
它与 Reflexion 有什么区别？
这两种方法分别在什么任务上做了实验？
```

也可以直接问“RAG 是什么”，这类基础概念题不需要检索。论文题的回答在相关语句后标注 `[1]`、`[2]`，末尾列出论文标题、来源和已有的发表时间。

证据不足时，程序会再次搜索；只找到部分依据时，回答有依据的部分并说明缺口。查不到的实验数字不会用猜测补上。与 LLM、RAG、Agent 领域无关的问题会拒答。输入 `/trace` 可以查看本轮执行记录。

只问一个问题，也可以直接运行：

```bash
python nano_claude.py --model deepseek-flash -p "Self-RAG 的核心贡献是什么？"
```

## 5. 保存对话和查看记忆

网页会自动保存会话。下列命令用于终端问答界面：

| 命令 | 用途 |
| --- | --- |
| `/corpus` | 查看论文数量和索引是否就绪 |
| `/trace` | 查看上一轮各阶段状态、耗时和失败原因摘要 |
| `/trace --full` | 查看完整输入、输出和审查记录 |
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

### 6.1 在网页导入

1. 打开“论文库”，选择或拖入 PDF、Markdown（`.md`）、TXT 文件。可一次选择多个文件，单个文件不超过 50 MB。
2. 等待页面显示“原文已保存”。导入后可以立即阅读原文，此时标记为“待更新索引”。
3. 点击“更新检索索引”。完成后显示“已加入检索”，回到问答空间即可提问。

文字文档使用 UTF-8 编码。扫描版 PDF 需要先做 OCR。导入重复文件不会添加第二份。索引在后台构建，页面可刷新；构建失败时，原有索引仍可使用，页面会显示失败状态。首次构建需要下载检索模型。

### 6.2 在终端导入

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

论文问答经过以下七步；基础概念题跳过检索和重排序，也不单独调用 Reflect 模型：

| 步骤 | 做什么 | 代码中的名称 |
| --- | --- | --- |
| 1 | 判断问题能否处理，是否需要补充信息 | Guardrails |
| 2 | 把“它”等指代补全，整理成可搜索的问题 | NLU |
| 3 | 同时按语义和关键词搜索论文 | Retrieve |
| 4 | 将更相关的段落排到前面 | Rerank |
| 5 | 判断证据覆盖了哪些问题，决定补搜、完整或部分回答 | Reflect |
| 6 | 解释背景知识，根据证据回答论文问题，检查结论与引用 | Generate |
| 7 | 更新当前讨论内容和历史记忆 | Memory |

| 路径 | 内容 |
| --- | --- |
| `nano_claude.py` | 程序入口和交互命令 |
| `web/app.py` | 网页 API、后台任务和问答流程接入 |
| `web/store.py` | 会话与任务的 SQLite 存储 |
| `web/library.py` | 文档原件、页码定位和索引更新 |
| `web/presentation.py` | 回答渲染和可读的流程记录 |
| `web/static/` | 网页布局、样式和交互，无需构建 |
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

只检查网页相关功能：`python -m pytest tests/test_web.py -q`。这组测试使用离线模型响应，覆盖会话恢复、原文导入、索引切换、引用渲染和请求校验，不调用付费 API。后端使用 [FastAPI](https://fastapi.tiangolo.com/)，复用 `ResearchPipeline`；新增前端时也可以直接调用 `/api/` 下的接口，接口定义见 `/openapi.json`。写入请求需要 `X-PaperAgent: workspace` 请求头。

检查多轮证据追问：

```bash
python -m pytest tests/test_conversation_evidence.py -q
python -m eval.run_conversation_checks --dry-run
python -m eval.run_conversation_checks --model deepseek-flash
```

第一条使用离线合成场景。最后一条使用两篇虚构论文、合成历史、真实检索模型和 API，检查引用追问、跨话题追问、错误旧结论纠正和证据不足。它不会读取你的会话或论文库，会消耗 API 额度；失败时返回非零退出码，详细记录保存在 `eval/results/conversation-checks/`。可用 `--case partial` 只重跑一个场景。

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
