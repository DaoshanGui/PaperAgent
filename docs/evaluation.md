# 评测指南

先按[开发指南](development.md)激活虚拟环境，下载[示例论文](usage.md#示例论文与终端)并建索引。在项目根目录运行命令，每次使用新的输出目录。

## 检查默认检索

首次运行时联网加载重排模型。已有缓存可直接运行两条 `make` 命令。

```bash
python - <<'PY'
from pathlib import Path
from retrieval.rerank import get_reranker

get_reranker(cache_dir=Path(".cache/models"))
PY
make baseline OUTPUT_DIR=eval/results/base-r
make check-scope
```

`make baseline` 检查示例库的排名和原文位置，`make check-scope` 检查指定论文范围内的检索结果。

## 使用独立题集

[留出集 H](../eval/holdout_v1/README.md) 单独建库。若已把指定版本的 PDF 放在 `eval/results/sources`，可去掉 `--download`。

```bash
python -m eval.holdout validate
python -m eval.holdout prepare --sources eval/results/sources --download \
  --corpus-dir eval/results/h-corpus --cache-dir .cache/models
make check-holdout HOLDOUT_DIR=eval/results/h-corpus OUTPUT_DIR=eval/results/base-h
```

## 对比两种排序

用 `evidence_rerank` 对比默认的 `hybrid_rerank`。先运行示例库 R，再用同一配置验证 H。将 `score` 换成 `verify` 可复核已有结果。

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m eval.ranking_quality score --suite R --corpus-dir corpus \
  --baseline eval/results/base-r --candidate eval/results/new-r --cache-dir .cache/models
python -m eval.ranking_quality score --suite holdout --corpus-dir eval/results/h-corpus \
  --baseline eval/results/base-h --candidate eval/results/new-h --cache-dir .cache/models \
  --development eval/results/new-r
```

在输出目录打开 `summary.json` 查看汇总，打开 `per_sample.jsonl` 查看每道题的排名和原文位置。

## 多论文问答

用 `python -m eval.passage_replay --help` 查看回放参数。已有回放结果时，指定 `--frozen-reads 结果文件.json`，无需模型推理即可核对补读次数、原文覆盖、引用位置和输入估算。

对比同一题集的两次实测时，将 `BEFORE` 和 `AFTER` 换成结果目录。[论文名称与别名题集](../eval/entity_v1/README.md)需单独建库。

```bash
python -m eval.compare_release BEFORE AFTER --paper-tasks
python -m eval.compare_release BEFORE AFTER --paper-holdout --corpus-dir eval/results/h-corpus
python -m eval.compare_release BEFORE AFTER --entity-holdout --corpus-dir eval/results/entity-corpus
```

## 在线实测与引用复核

用 `python -I -B eval/provider_sample.py --help` 查看实测参数。用 `python -m eval.judge_evidence --help` 查看语义评测参数，复核引用时指定 `--mode cited` 和 `--predictions 实测目录`。

在线实测和启用 `--online` 的语义评测会产生 API 费用，请用 `--max-requests` 设置请求上限。离线复核使用已有记录。
