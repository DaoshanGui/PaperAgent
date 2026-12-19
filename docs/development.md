# 开发与回归指南

只想启动网页、切换排序或导入示例论文时，参见[使用指南](usage.md)。修改代码前可先查阅[系统架构](architecture.md)。

## 1. 准备环境

在项目根目录使用 Python 3.11。macOS 可按持续集成使用锁定依赖。其他平台如果缺少对应安装包，可改用 `requirements-dev.txt`。

```bash
python3.11 -m venv .venvs/paperagent
source .venvs/paperagent/bin/activate
python -m pip install -r requirements.lock.txt
make check
```

`make check` 不读取个人会话或调用付费 API。未准备公开论文时有一项依赖正文的输入构建测试会跳过。需要完整检查时，依照[示例论文与终端](usage.md#示例论文与终端)准备语料、向量、BM25 索引与本地模型，再重跑。

## 2. 按改动选择验证

| 改动 | 先运行 | 再核对 |
|---|---|---|
| 解析、切分、排序或过滤 | `make baseline`、`make check-scope` | 逐题前十名、限定范围和空结果。改动模型或语料时单独建实验目录。 |
| 候选分配或可选重排 | `python -m pytest tests/test_evidence_ranking.py` | 按[检索对照](evaluation.md#第十阶段检索对照)先在 R 选定方案，再对 H 单次验证，保留旧策略的输出。 |
| 证据指标或留出集 | `python -m pytest tests/test_evidence_evaluation.py`、`python -m eval.holdout validate` | 校验[数据分离](../eval/holdout_v1/README.md)、原文位置和全请求分母。已有语义收据可离线复算。 |
| 引用、档案和记忆 | `python -m pytest tests/test_long_memory.py tests/test_personal_profile.py` | `make check-memory`、`make check-compression`，检查重启恢复、原文和来源。 |
| 取证和执行状态 | `make check-agents OUTPUT_DIR=eval/results/agent-dev-01` | 逐条查看 `status`、实际工具、可核验引用与用量。 |
| 工作区和索引 | `python -m pytest tests/test_session_store.py tests/test_library_index.py` | 在临时工作区演练迁移，用 `make check-performance` 检查读取次数，`make check-vectors` 核对真实向量。 |
| Web 和阅读器 | `make check-browser` | 按[浏览器准备说明](evaluation.md#第七阶段回归)配置 Node、Playwright 和 Chrome。 |

1. 用能失败的最小用例复现问题。修复后保留用例，运行关联检查和完整的 `make check`。
2. 每次评测写到新目录。保留冻结输入和历史结果。核对提交、配置、模型、数据、样本数和真实执行路径。中断、跳过、降级和缺失用量分别记录。
3. 本地可用 `PYTHON=/绝对路径/python` 和 `CACHE_DIR=/绝对路径/models` 指定现有环境和模型。使用工作树时，显式传参可避免误用另一个版本的代码。
4. 只在明确预算下执行付费评测。离线测试和浏览器测试都无需真实密钥。报告只保留必要的结果，避免提交凭据、私人原文、个人档案或完整会话。

## 3. 旧工作区演练和实际回退

下面的演练需要本地有原版提交。脚本在临时目录里调用旧程序生成合成会话和笔记，随后检查迁移中断、升级、重开、续聊和恢复。参数指定受信任的源码目录。不要传入个人工作区。

```bash
old=$(mktemp -d)
git archive 2d1b5dd | tar -x -C "$old"
make check-migration SOURCE_ROOT="$old"
```

实际升级和回退按以下顺序进行。

1. 停止所有会写入数据目录的进程。复制完整的工作区到独立备份，包含数据库、可能存在的 WAL 文件、原件和索引。保留启动配置与外部语料路径。
2. 先在副本上验证。若设置或原文使用绝对路径，确保它们也指向隔离的副本，避免误改原索引。升级后用 `python -m web.check_sessions --data-dir 工作区目录` 只读检查，再核对历史会话、笔记、档案与引用。
3. 数据库升级失败时，先停服并保留失败现场。需要退回旧代码时，恢复整份停服备份到原路径，使用匹配的旧程序重新打开。升级后的新增记录需另行保留，恢复旧备份不会自动合并它们。不要只降低 `user_version`。
4. 仅需撤回最近一次索引发布时，使用论文库的“回滚索引”。该操作不回退数据库结构。

## 4. 代码导航

从[系统架构](architecture.md)查看入口、数据流和模块边界。评测相关的入口按用途分为[正式 Agent 回放](evaluation.md#第八阶段回归)、[证据指标](evaluation.md#第九阶段证据评测)和[检索策略对照](evaluation.md#第十阶段检索对照)。[题集说明](../eval/data/README.md)列出各组样本的关系与使用范围。
