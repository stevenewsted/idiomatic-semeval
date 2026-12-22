# Idiomatic vs. Literal — Test Case Research (2026-12-03)

> Full ranked report from ResearchTestCases subagent (claude-opus-5) — sources in that agent's output.

## Recommended stack
1. **SemEval 2022 Task 2a (primary)** — 8,683 examples EN/PT-BR/GL, 50 MWEs/lang. Perfect i/l alignment; harness's reference dataset. `github.com/H-TayyarMadabushi/SemEval_2022_Task2-idiomaticity`
2. **MAGPIE (secondary scale)** — 56k instances / 1,967 types (HF filtered 44k). CC-BY-4.0 `gsarti/magpie`
3. **FLUTE idiom split (NLI robustness)** — 2,018 pairs, 250 test. AFL-3.0 `ColumbiaNLP/FLUTE`, uses FLUTE_TEMPLATE

Honourable mentions: EPIE (spans only, no i/l), VNC-Tokens (~3k, 53 V-N types, small).

See agent://ResearchTestCases for full tables, baselines, and integration notes.
