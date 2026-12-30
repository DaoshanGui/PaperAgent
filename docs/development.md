# 开发指南

## 准备环境

在项目根目录使用 Python 3.11。macOS 可按持续集成的方式安装锁定依赖。其他平台若安装失败，改用 `requirements-dev.txt`。

```bash
python3.11 -m venv .venvs/paperagent
source .venvs/paperagent/bin/activate
python -m pip install -r requirements.lock.txt
make check
```

`make check` 离线运行 Ruff、mypy 和 pytest。需要用到论文正文时，先准备[示例论文](usage.md#示例论文与终端)。

## 按改动选择检查

| 改动 | 补充检查 |
|---|---|
| 检索、排序或过滤 | 按[评测指南](evaluation.md)复核全库和限定范围结果 |
| 索引 | `make check-performance` 检查增量构建，`make check-vectors` 对比全量向量 |
| 取证策略 | `make check-agents OUTPUT_DIR=eval/results/agents-01` |
| 会话与记忆 | `make check-memory` 检查重启恢复，`make check-compression` 检查长对话 |
| 网页问答与引用定位 | `make check-browser` 检查默认模式，`python -m tests.browser_fixture --planned` 检查分步取证策略 |
| 工作区功能 | `python -m tests.browser_fixture --suite` 检查会话、书目、阅读器、项目、导出、预算、恢复与外观 |
| 数据库迁移 | `make check-migration SOURCE_ROOT=/path/to/old-source`，提供 Git 提交 `2d1b5dd` 的源码目录 |

浏览器检查需要 Node.js、Playwright 和 Chromium，使用临时工作区。这些检查不调用付费模型。可用 `PYTHON` 和 `CACHE_DIR` 指定解释器和模型缓存。

[代码导航](architecture.md) · [数据库升级和检查](memory.md#数据库升级和检查)
