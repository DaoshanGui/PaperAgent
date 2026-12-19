# PaperAgent

用中文读论文、比较方法、接着上文追问。点击回答中的引用，可以在右侧打开原始 PDF，查看高亮的依据；选中一段原文，还可以就这段话提问。

选中原文后点击“划线批注”，或点击回答引用旁的“存笔记”保存结论与依据。在阅读侧栏打开“本篇笔记”，可以编辑批注、跳回原文，也可以导出 Markdown。

同一篇论文在回答中沿用同一个编号。比如两处 `[1]` 分别引用第 2 页和第 7 页，点击和保存时各自对应所在结论的证据段落。升级后点击一次“更新检索索引”，后续回答即可使用新位置。旧回答保留原貌，缺少可核验位置时只打开论文。

## 会话升级

新版首次打开已有工作区时会自动升级数据库。需要回退旧版本时，请在升级前停服并备份完整数据目录。运行 `python -m web.check_sessions --data-dir .paperagent` 可以只读检查已有数据库。详见[存储、升级和恢复](docs/memory.md#数据库升级和检查)。

## 启动网页

准备 Git、Python 3.11 或更新版本，以及 DeepSeek API Key。论文检索在本机运行，模型问答会使用 API 额度。

**macOS / Linux** 在终端运行下面三行。**Windows** 先在管理员 PowerShell 运行 `wsl --install -d Ubuntu-24.04`，按提示重启并打开 Ubuntu。在 Ubuntu 中运行 `sudo apt update && sudo apt install -y git python3 python3-venv`，再执行同样三行。

```bash
git clone https://github.com/DaoshanGui/PaperAgent.git
cd PaperAgent
python3 start.py
```

首次启动会安装依赖、提示输入密钥并打开网页。以后在项目目录运行 `python3 start.py` 即可，macOS 也可双击 `start.command`。网页地址是 [127.0.0.1:8000](http://127.0.0.1:8000)。使用时保持终端打开，按 `Ctrl+C` 停止。

## 导入论文并提问

1. 在“论文库”拖入 PDF、Markdown 或 TXT，点击“更新检索索引”。首次建索引需要联网下载模型。
2. 显示“已加入检索”后，在“问答空间”提问，例如“这篇论文是怎么做实验的？”，再问“哪一段支持这个结论？”
3. 想找更多文献时，开启“联网模式”，输入“从 arXiv 找两篇相关论文并导入”。

在左侧 **个人档案** 可以查看、修改或删除跨会话使用的回答偏好、身份背景、研究方向和当前研究问题。也可以在聊天里说“以后回答先给结论”或“我的研究方向是长对话记忆”。只想临时调整时，说“这次回答简短一点”。

填好“当前研究问题”并开启阅读关联提示后，阅读器会用已配置的模型检查正在看的原文。遇到相关段落时，展开“与当前研究问题的关联”，点击“定位原句”即可核对。

## 示例论文与终端

要试用项目提供的 [20 篇示例论文](corpus/selected_papers.md)，先完成一次网页启动，再在项目目录运行：

```bash
source .venvs/paperagent/bin/activate
python -m corpus.acquire_selected
python -m corpus.build_index --cache-dir .cache/models --device cpu --batch-size 8
python nano_claude.py --model deepseek-flash
```

试问“Self-RAG 的核心贡献是什么？”。输入 `/corpus` 检查索引状态，`/trace` 查看回答过程，`/help` 查看其他命令。示例库显示 `missing`、`incomplete` 或 `stale` 时，重新执行上面的下载和建索引命令。

网页可以在空库中直接导入自己的文档。仅有书目信息的示例论文不会占用新论文库。后来下载示例论文时，回到原工作区点击“更新检索索引”即可。重启也会补齐本地可用的正文和原文。已有网页索引时，更新索引后才能检索新加入的文档。

更新结果按实际生成检索段落的论文计数。缺少正文、与其他论文正文重复或没有可用段落的文档会单独提示，已保存的原文和笔记仍可保留。新索引校验或发布失败时继续使用原索引。

有上一版索引时，论文库会显示“回滚索引”。切换前会重新校验副本，回滚只改变检索范围和结果，保留原文、会话与笔记。磁盘需要容纳当前版、上一版和构建时的临时文件。详见[证据定位和回滚验证](docs/evaluation.md#第四阶段回归)。

## 问答与核验

回答生成时，网页会标明尚未核验的草稿。完成引用与事实审查后，才能点击引用或保存对应笔记。生成中断时不会把草稿写入会话记忆。

默认沿用本地工具取证策略。用 `python -m web --strategy planned` 或 `python nano_claude.py --strategy planned` 可以试用分任务取证。在网页“查看回答过程”或终端 `/trace` 中查看每篇论文获取和核验的段落、未解决的问题以及本轮预算。启动参数仅对当次运行生效。

试用第十阶段重排可运行 `python -m web --ranking evidence_rerank` 或 `python nano_claude.py --ranking evidence_rerank`。这个选项适用于 `tools` 和 `planned`，重排本身不调用付费模型。省略参数沿用原排序。详见[同条件检索对照](docs/evaluation.md#第十阶段检索对照)。

## 评测与设计

第九阶段增加[原文覆盖、语义支持和独立留出集](docs/evaluation.md#第九阶段证据评测)。`make baseline` 保留 R 的三组旧排名，同时复查同篇原文证据。`python -m eval.holdout validate` 可以离线检查独立题集。付费判定需要显式开启。

开发入口见[系统架构](docs/architecture.md)和[开发与回退指南](docs/development.md)。[第八阶段回归](docs/evaluation.md#第八阶段回归)区分全库检索、正式 Agent 条件回放和 DeepSeek 在线小样本。在线首测发现完整回答可能因为空缺失项而中断。修复后两道失败题已单独复核，完整样本分数仍保留首次结果。

有公开示例库时，可运行 `make check-compression` 检查六组长对话中每次保存恢复后的事实、来源和压缩效果。用 `make check-migration SOURCE_ROOT=旧版源码路径` 在临时目录演练升级和回退。这两项均不请求付费模型。

安装 `requirements-dev.txt` 中的依赖后，运行 `make check` 做离线回归检查。准备好示例语料、索引和模型缓存后，运行 `make baseline` 复核全库排名，运行 `make check-scope` 复核限定论文的排名。运行 `make check-agents OUTPUT_DIR=eval/results/agent-run-01` 对照三种取证策略。运行 `make check-memory` 重放 100 轮和 500 轮合成会话，验证存储增长、历史事实保留和重启恢复。这五条命令都不调用付费 API。详见[评测指南](docs/evaluation.md)。

第七阶段增加了三项独立检查。运行 `make check-performance` 统计索引读取和增量编码，`make check-vectors` 用本机 BGE-M3 对照全量重建，`make check-browser` 验证长 PDF 分页、事件断线恢复、取消、引用与笔记。运行环境、对照口径和任务时限配置见[第七阶段回归](docs/evaluation.md#第七阶段回归)。

50 道验证题上，混合检索加重排序的段落 Recall@5 为 **39.98%**。在固定论文证据的 220 轮问答中，优化后平均每轮 API Token 减少 **33.39%**。见[评测指南与指标说明](docs/evaluation.md)和[会话记忆设计](docs/memory.md)。
