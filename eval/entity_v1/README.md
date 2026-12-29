# 论文名称与别名题集

4 道双论文问题，覆盖 8 篇独立论文。在项目根目录运行以下命令。

```bash
python -m eval.holdout validate --entity
python -m eval.holdout prepare --entity --sources eval/results/entity-sources --download \
  --corpus-dir eval/results/entity-corpus --cache-dir .cache/models
```

已有下列 PDF 时，把文件放到 `eval/results/entity-sources` 并去掉 `--download`。实测与对比见[评测指南](../../docs/evaluation.md#多论文问答)。

| 文件名 | 公开论文 |
|---|---|
| `ax170603762.pdf` | [Attention Is All You Need](https://arxiv.org/abs/1706.03762v7) |
| `ax181004805.pdf` | [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805v2) |
| `ax210609685.pdf` | [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685v2) |
| `ax230514314.pdf` | [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314v1) |
| `ax220302155.pdf` | [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155v1) |
| `ax220315556.pdf` | [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556v1) |
| `ax170706347.pdf` | [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347v2) |
| `ax230518290.pdf` | [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290v3) |
