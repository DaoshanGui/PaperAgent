# 使用指南

首次使用请按[快速启动](../README.md#启动网页)安装并导入论文。“联网模式”控制 arXiv 检索。使用本地论文问答时，模型仍会调用 API。

## 在 Windows 上启动

1. 在管理员 PowerShell 运行 `wsl --install -d Ubuntu-24.04`，按提示重启并打开 Ubuntu。
2. 在 Ubuntu 中运行 `sudo apt update && sudo apt install -y git python3 python3-venv`，再执行[启动命令](../README.md#启动网页)。

## 示例论文与终端

完成首次启动后，在项目目录运行以下命令。[20 篇示例论文](../corpus/selected_papers.md)只需下载和建索引一次。

```bash
source .venvs/paperagent/bin/activate
python -m corpus.acquire_selected
python -m corpus.build_index --cache-dir .cache/models --device cpu --batch-size 8
python nano_claude.py --model deepseek-flash
```

试问“Self-RAG 的核心贡献是什么？”。用 `/corpus` 查看索引状态，`/trace` 查看回答过程。要在网页中使用示例论文，请在“论文库”更新检索索引。

## 启动选项

先停止原服务，在项目目录运行 `source .venvs/paperagent/bin/activate`。以下选项只对本次启动生效，无需重建索引。

| 用途 | 命令 |
|---|---|
| 默认网页 | `python3 start.py` |
| 分任务查找证据 | `python -m web --strategy planned` |
| 试用新的段落排序 | `python -m web --ranking evidence_rerank` |

用 `python -m web` 启动后，手动打开[本地网页](http://127.0.0.1:8000)。终端可将命令中的 `python -m web` 换成 `python nano_claude.py`。新排序支持 `tools` 和 `planned`。

## 常见问题

| 问题 | 处理方式 |
|---|---|
| 端口被占用 | 运行 `python3 start.py --port 8001`。 |
| 上传后搜不到 | 更新检索索引，检查论文是否缺少正文、重复或没有可用段落。 |
| 同一编号跳到不同页面 | 同一篇论文共用编号。点击具体结论旁的引用，核对该处原文。 |
| 想撤销索引更新 | 有上一版时点击“回滚索引”，原文、会话和笔记会保留。 |
