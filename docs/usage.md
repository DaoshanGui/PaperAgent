# 使用指南

首次使用请按[快速启动](../README.md#启动网页)安装并导入论文。打开“加搜 arXiv”可扩展检索范围。使用本地论文问答时，模型仍会调用 API。

## 使用工作台

1. 首页可以继续上次会话、回到最近阅读的页码，或从笔记定位原文。按 `⌘ K` 或 `Ctrl K` 搜索标题。
2. 推荐问题和选中的原文只填入输入框。未发送的草稿按工作区和会话保存在当前浏览器，提交成功或清空输入框后移除。
3. 将鼠标停在引用编号上可预览摘录，点击可查看原文。可在参考文献旁存笔记，也可以复制带出处的回答或 Markdown。
4. 从首页或搜索打开论文时，可以手动开启本次阅读关联。手机上选中原文提问会返回输入框。

## 整理和选择论文

1. 点“整理”选择或新建分类，用逗号或回车添加标签，点星标收藏。整理和筛选在本地完成，无需更新索引。
2. 可以同时按关键词、分类、标签、检索状态和收藏筛选。添加多个标签时，只显示同时包含这些标签的论文。
3. 勾选一篇或多篇可检索的论文，切换筛选条件可以继续勾选。展开“已选”核对名单，再点“在所选论文中提问”。
4. 限定会话只查所选原文。点“换论文”重新选择并开启新会话，原会话和草稿保留。点“全库提问”返回工作台，可按需开启“加搜 arXiv”。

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

## 多论文问答

首次安装后，按 `Ctrl+C` 停止原服务，在项目目录运行以下命令，再打开[本地网页](http://127.0.0.1:8000)。已有索引可以直接使用。

```bash
source .venvs/paperagent/bin/activate
python -m web --strategy planned
```

1. **指定论文。** 例如“比较 Reflexion 和 Self-Refine 的核心贡献”。如果简称对应多篇论文，按提示补充完整标题或论文 ID。
2. **核对分篇结果。** 在“用量与回答过程”中展开“查看回答过程”，在“证据覆盖与预算”中查看每篇论文有多少段原文通过核验，哪些问题还缺证据。
3. **查看原句。** 点击结论旁的引用，阅读器会高亮支持该结论的一个或多个片段。跨页时，点击页码切换位置。

## 启动选项

以下选项仅对本次启动生效。使用 `python -m web` 前，请先激活虚拟环境。

| 用途 | 命令 |
|---|---|
| 默认网页 | `python3 start.py` |
| 分篇取证和原句定位 | `python -m web --strategy planned` |
| 分篇取证并启用证据重排 | `python -m web --strategy planned --ranking evidence_rerank` |

默认策略为 `tools`。要单独启用证据重排，运行 `python -m web --ranking evidence_rerank`。在终端问答时，将命令中的 `python -m web` 换成 `python nano_claude.py`。

## 常见问题

| 问题 | 处理方式 |
|---|---|
| 端口被占用 | 运行 `python3 start.py --port 8001`。 |
| 上传后搜不到 | 更新检索索引，检查论文是否缺少正文、重复或没有可用段落。 |
| 同一编号跳到不同页面 | 同一篇论文共用编号。点击具体结论旁的引用，核对该处原文。 |
| 想撤销索引更新 | 有上一版时点击“回滚索引”，原文、会话和笔记会保留。 |
