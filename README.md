# Can LLMs spot idioms?

Benchmarking fine-tuned encoders vs zero-shot LLMs on idiomaticity detection (SemEval 2022 Task 2A).

## TL;DR

Fine-tuned encoders (14M–184M) dominate zero-shot LLMs (1B–549B) on binary idiomatic/literal classification. Best encoder (ModernBERT-base, 149M) hits **1.000 macro F1 on n=100**; the best LLM (Llama 3.2 1B) manages 0.29. The gap holds at n=20 and n=100. For *detection*, use a small encoder as a filter; use an LLM for the next step (*rewriting* into plain language).

![Size vs F1 (n=100)](dotplot-n100.svg)

*Active params on log scale — MoE active (solid) / total (hollow); Anthropic sizes `*` are Vertex TPS estimates. [Interactive version → GitHub Pages](https://stevenewsted.github.io/idiomatic-semeval/dotplot-n100-echarts.html).*

## Dataset

SemEval 2022 Task 2A — English split, idiomatic (`i`) vs literal (`l`) labels. Download via `data/` (see `semeval_loader.py`) or from [H-TayyarMadabushi/SemEval_2022_Task2-idiomaticity](https://github.com/H-TayyarMadabushi/SemEval_2022_Task2-idiomaticity). Raw `data/` is gitignored; cite the task.

## Reproduce

```bash
# Encoders (3 epochs, see encoder_baseline.py)
python encoder_baseline.py  # trains + evals on train-EN n=100

# LLMs (zero-shot, single-char i/l output)
python run_eval.py          # uses models.yaml + LM Studio / EnMaaS

# Chart
open dotplot-n100-echarts.html
```

Sizes in the chart are active params (MoE models show `active / total`, e.g. GLM-5.3 40B/744B). Anthropic sizes marked `*` are Google Vertex throughput-derived ballparks (see chart footnotes).

## Project contents

- `eval.py`, `encoder_baseline.py`, `run_eval.py`, `semeval_loader.py` — harness
- `models.yaml` — model roster (no secrets)
- `results/` — raw eval JSONs (macro F1 + valid rates)
- `dotplot-n100-echarts.html` — ECharts + Tailwind size-vs-F1 figure

`checkpoints/` and `data/` are not committed (see `.gitignore`).
