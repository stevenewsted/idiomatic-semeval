"""
Idiomaticity Detection Eval harness — Phelps et al. (2024), arXiv:2405.09279
Implements spec from .claude/skills/idiomaticity-detection-eval/SKILL.md
"""
import re
from sklearn.metrics import f1_score

PROMPT_TEMPLATE = (
    "Disambiguate whether the given expression is used idiomatically or "
    "literally in the given context, returning 'i' if the expression is "
    "being used idiomatically or 'l' if literally. Expression: {pie}. "
    "Context: {context}. Only return one letter (i or l)."
)

SYSTEM_PROMPT_STRICT = "You are a classifier. Answer with exactly one character: i or l. No other text."

FLUTE_TEMPLATE = "Sentence 1: {premise} Sentence 2: {hypothesis}."

def build_prompt(pie: str, context: str, few_shot_examples: list[dict] | None = None) -> str:
    prefix = ""
    if few_shot_examples:
        for ex in few_shot_examples:
            prefix += PROMPT_TEMPLATE.format(pie=ex["pie"], context=ex["context"]) + f" Answer: {ex['label']}\n"
    return prefix + PROMPT_TEMPLATE.format(pie=pie, context=context)

def normalize_prediction(raw: str) -> str | None:
    """Strict: only 'i' or 'l' (case-insensitive, stripped) — extra text = invalid per protocol."""
    if raw is None:
        return None
    t = raw.strip().lower()
    return t if t in ("i", "l") else None

# Lenient parser: extracts i/l intent from verbose outputs (e.g. "idiomatic" -> i, "literally" -> l)
_LENIENT_PATTERNS = [
    (re.compile(r"\bidiomatic\w*\b", re.I), "i"),
    (re.compile(r"\bfigurativ\w*\b", re.I), "i"),
    (re.compile(r"\bnon[-\s]?literal\b", re.I), "i"),
    (re.compile(r"\bliteral\w*\b", re.I), "l"),
    (re.compile(r"\bcontradiction\b", re.I), "i"),  # FLUTE mapping
    (re.compile(r"\bentailment\b", re.I), "l"),
]

def normalize_lenient(raw: str) -> str | None:
    """Lenient: tries strict first, then word-level heuristics, then single-letter in text."""
    strict = normalize_prediction(raw)
    if strict:
        return strict
    if not raw:
        return None
    t = raw.strip()
    # Try word patterns first (more reliable than bare letter)
    for pat, label in _LENIENT_PATTERNS:
        if pat.search(t):
            return label
    # Fallback: isolated single letter i/l in response
    m = re.search(r"(?:^|[\s\"'`\[\(])\s*([il])\s*(?:[\s\"'`\]\)\.,;!]|$)", t, re.I)
    if m:
        return m.group(1).lower()
    return None

def compute_macro_f1(predictions: list[str], gold: list[str]) -> float:
    valid = [(p, g) for p, g in zip(predictions, gold) if p in ("i", "l")]
    if not valid:
        return 0.0
    preds, golds = zip(*valid)
    y_true = [1 if g == "i" else 0 for g in golds]
    y_pred = [1 if p == "i" else 0 for p in preds]
    f1_0 = f1_score(y_true, y_pred, pos_label=0, zero_division=0)
    f1_1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    return (f1_0 + f1_1) / 2

def evaluate(predictions: list[str], gold: list[str]) -> dict:
    valid_rate = sum(1 for p in predictions if p in ("i", "l")) / len(predictions) if predictions else 0
    return {
        "macro_f1": compute_macro_f1(predictions, gold),
        "valid_rate": valid_rate,
        "n": len(gold),
        "n_valid": sum(1 for p in predictions if p in ("i", "l")),
    }

def evaluate_both(strict_preds: list[str], lenient_preds: list[str], gold: list[str]) -> dict:
    """Dual scoring: strict (spec) + lenient (overall picture)."""
    s = evaluate(strict_preds, gold)
    l = evaluate(lenient_preds, gold)
    return {
        "macro_f1": s["macro_f1"],
        "macro_f1_lenient": l["macro_f1"],
        "valid_rate": s["valid_rate"],
        "valid_rate_lenient": l["valid_rate"],
        "n": s["n"],
        "n_valid": s["n_valid"],
        "n_valid_lenient": l["n_valid"],
    }
