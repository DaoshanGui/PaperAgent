# PaperAgent

用中文读论文、对比多篇研究，点击回答中的引用核对原文。把会话、笔记和图表放进研究项目，按自定义维度整理证据。

## 启动网页

准备 Git、Python 3.11 或更高版本和 DeepSeek API Key。在 macOS、Linux 或 [Windows 的 WSL 环境](docs/usage.md#在-windows-上启动)中运行以下命令。

```bash
git clone https://github.com/DaoshanGui/PaperAgent.git
cd PaperAgent
python3 start.py
```

首次启动会安装依赖、提示输入密钥并打开[本地网页](http://127.0.0.1:8000)。按 `Ctrl+C` 停止。下次运行 `python3 start.py` 即可，macOS 也可双击 `start.command`。

## 导入论文并提问

1. 在“论文库”拖入 PDF、Markdown 或 TXT，点击“更新检索索引”。首次建索引需要联网下载模型。
2. 勾选要比较的论文，点击“在所选论文中提问”。追问会沿用相同范围。在“用量与预算”中选择“深入”，可按论文分别取证。
3. 点击回答中的引用，查看原句和上下文。选中文字可追问或批注，也可以框选 PDF 图表做笔记。

> 试问“这两篇论文分别用了哪些数据集和评价指标？请列出对应的原文依据。”

检索和笔记整理在本机完成。模型问答及手动开启的阅读关联会向模型服务发送相关内容并产生费用。可在[用量与预算](docs/usage.md#用量与预算)设置每日上限或切换到“仅本地”。

## 继续研究

| 想做什么 | 从哪里开始 |
|---|---|
| 查找原文、历史问答和笔记 | 按 `⌘ K` 或 `Ctrl K`，点击结果直接定位 |
| 分类、标记阅读进度或管理版本 | [论文库](docs/usage.md#整理和选择论文) |
| 整理批注，导出 Markdown 或 JSON | [笔记中心](docs/usage.md#整理和导出笔记) |
| 跨会话对比证据，导出 Excel、CSV 或 Markdown | [研究项目](docs/usage.md#研究项目) |
| 备份、恢复或迁移资料 | [数据与备份](docs/memory.md#备份与迁移) |

旧版升级前请先[备份数据目录](docs/memory.md#数据库升级和检查)。

[使用指南](docs/usage.md) · [示例论文与终端](docs/usage.md#示例论文与终端) · [开发指南](docs/development.md) · [评测指南](docs/evaluation.md)
