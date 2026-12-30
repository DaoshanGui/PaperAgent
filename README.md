# PaperAgent

用中文阅读论文、比较方法、连续追问。点击结论旁的引用，回到原文核对依据、划线批注或保存笔记。

## 启动网页

准备 Git、Python 3.11 或更高版本和 DeepSeek API Key。论文索引和检索在本机运行，问答会将问题和相关片段发送给模型，产生 API 费用。

在 macOS 或 Linux 的终端运行以下命令。Windows 用户可在 [WSL 的 Ubuntu 环境](docs/usage.md#在-windows-上启动)中运行。

```bash
git clone https://github.com/DaoshanGui/PaperAgent.git
cd PaperAgent
python3 start.py
```

首次启动会安装依赖、提示输入密钥并打开 [本地网页](http://127.0.0.1:8000)。使用时保持终端打开，按 `Ctrl+C` 停止。下次在项目目录运行 `python3 start.py` 即可，macOS 也可双击 `start.command`。

## 导入论文并提问

1. 在“论文库”拖入 PDF、Markdown 或 TXT，点击“更新检索索引”。首次建索引需要联网下载模型。
2. 点击“整理”设置分类和标签，点星标收藏。可按分类、标签、收藏和检索状态筛选。
3. 回到“工作台”提问，或勾选可检索的论文，点击“在所选论文中提问”。追问沿用本会话的范围，草稿按会话保存在当前浏览器。
4. 回答核验后，点击引用查看原文。选中文字可以追问或用不同颜色划线批注。在“笔记中心”按研究主题归集笔记，导出 Markdown 或 JSON。

按 `⌘ K` 或 `Ctrl K` 在本地搜索论文原文、历史问答和笔记，点击结果即可跳转。开启“加搜 arXiv”可搜索并导入论文。在“个人档案”中可以管理跨会话偏好和研究问题。

## 多论文问答

在“用量与预算”选择[深入模式](docs/usage.md#多论文问答)，可以用论文简称一次问多个问题。

> AgentBench 采用了什么推理策略？WebArena 如何保证实验环境可复现？

PaperAgent 会分别查找每篇论文的证据。点击具体结论旁的引用，可以查看对应原句和跨段的高亮片段。点“证据对照与导出”可逐篇核对结论和出处，下载 Markdown、CSV 或 BibTeX。

在“研究项目”关联论文、会话和笔记，打开证据矩阵，按自定义维度整理原文和个人判断，可导出 Excel、CSV 或 Markdown。

## 更多说明

在“数据与备份”下载和恢复工作区。升级旧版前，请先停服并备份数据目录。新版首次打开时会自动升级数据库，详见[升级与恢复](docs/memory.md#数据库升级和检查)。

[使用指南](docs/usage.md) · [示例论文与终端](docs/usage.md#示例论文与终端) · [启动选项](docs/usage.md#启动选项) · [开发指南](docs/development.md) · [评测指南](docs/evaluation.md)
