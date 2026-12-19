# 使用指南

[快速启动](../README.md#启动网页) · [示例论文](#示例论文与终端) · [启动选项](#启动选项) · [常见问题](#常见问题)

## 在 Windows 上启动

1. 在管理员 PowerShell 运行 `wsl --install -d Ubuntu-24.04`，按提示重启并打开 Ubuntu。
2. 在 Ubuntu 中运行 `sudo apt update && sudo apt install -y git python3 python3-venv`。
3. 在 Ubuntu 终端执行 [README 的启动命令](../README.md#启动网页)。以后仍在 Ubuntu 中进入项目目录运行 `python3 start.py`。

## 阅读和记录

1. 在“问答空间”输入“这篇论文解决了什么问题？”，再追问“哪些实验支持这个结论？”。回答生成时显示草稿，核验完成后可以点击引用或存笔记。
2. 同一篇论文使用同一个编号。即使两处都标成 `[1]`，也可以分别指向第 2 页和第 7 页。点击具体结论旁的引用核对原文，点“存笔记”保存这条结论及其依据。
3. 在阅读器中选中文字，点击“选中文字后提问”或“划线批注”。打开“本篇笔记”可以编辑、跳回原文或导出 Markdown。
4. 需要扩展文献时，开启“联网模式”，试问“从 arXiv 找两篇相关论文并导入”。本地模式关闭 arXiv 检索，模型问答仍会使用 API。

## 个人档案

在“个人档案”中查看、编辑或删除跨会话偏好与研究方向。想长期保留时可以说“以后回答先给结论”，临时调整可以说“这次回答简短一点”。

填写“当前研究问题”并开启阅读关联提示后，模型会检查正在阅读的片段，可能产生额外用量。展开“与当前研究问题的关联”，点击“定位原句”即可核对。

## 示例论文与终端

完成首次启动后，在项目目录下载 [20 篇示例论文](../corpus/selected_papers.md)并建立索引。后续使用同一份示例库时可以跳过下载和建索引。

```bash
source .venvs/paperagent/bin/activate
python -m corpus.acquire_selected
python -m corpus.build_index --cache-dir .cache/models --device cpu --batch-size 8
python nano_claude.py --model deepseek-flash
```

试问“Self-RAG 的核心贡献是什么？”。输入 `/corpus` 查看索引状态，`/trace` 查看回答过程，`/help` 查看其他命令。要在已有网页工作区使用示例论文，请回到“论文库”更新检索索引。

## 启动选项

`python3 start.py` 负责准备环境、配置密钥和打开网页。若要指定取证或排序方式，请先用 `Ctrl+C` 停止原服务，在项目目录运行 `source .venvs/paperagent/bin/activate`，再选一条命令。直接运行 `python -m web` 后，手动打开 [本地网页](http://127.0.0.1:8000)。

| 目的 | 命令 |
|---|---|
| 使用默认方式启动网页 | `python -m web` |
| 试用分任务取证 | `python -m web --strategy planned` |
| 在网页试用新的段落排序 | `python -m web --ranking evidence_rerank` |
| 在终端试用新的段落排序 | `python nano_claude.py --ranking evidence_rerank` |

默认取证策略为 `tools`，默认排序为 `hybrid_rerank`。可选的 `evidence_rerank` 适用于 `tools` 和 `planned`。切换排序无需重建索引，重排在本地完成。省略参数再启动即可恢复默认设置。在网页的“查看回答过程”或终端的 `/trace` 中可以核对实际取证情况。

## 常见问题

| 遇到的情况 | 处理方式 |
|---|---|
| 8000 端口被其他程序占用 | 用 `python3 start.py --port 8001` 选择其他端口。若原服务仍在运行，请先停止它再切换选项。 |
| 已上传论文，检索却找不到 | 在“论文库”点击“更新检索索引”，查看是否提示缺少正文、正文重复或没有可用段落。首次建索引需要联网下载模型。 |
| 终端显示 `missing`、`incomplete` 或 `stale` | 按[示例论文与终端](#示例论文与终端)重新下载缺失文件并建索引。 |
| 旧回答的引用只能打开论文 | 更新检索索引供后续回答使用。旧回答缺少可核验位置时按论文打开。 |
| 想撤销最近一次索引更新 | 有可用副本时点击“回滚索引”。回滚会恢复上一版检索范围，保留原文、会话和笔记。 |
| 准备升级或回退程序 | 先停服并备份完整数据目录。按[升级和恢复说明](memory.md#数据库升级和检查)检查数据库，回退程序时使用匹配的备份。 |
