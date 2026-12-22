"""
Loader for SemEval 2022 Task 2A (idiomaticity detection).
Source: data/semeval-repo/SubTaskA/Data/*.csv and TestData/test.csv
"""
import csv
from pathlib import Path

REPO = Path(__file__).parent / "data" / "semeval-repo" / "SubTaskA"

def load_dev():
    """Return list of {id, mwe, context, previous, next, language, label} from dev.csv joined with dev_gold.csv on ID.

    The labeled, scoreable local benchmark (739 rows: 466 EN / 273 PT)."""
    gold = {}
    with open(REPO / "Data/dev_gold.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gold[r["ID"]] = "i" if r["Label"].strip() == "1" else "l"
    rows = []
    with open(REPO / "Data/dev.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            label = gold.get(r["ID"])
            if label is None:
                continue
            rows.append({
                "id": r["ID"],
                "mwe": r["MWE"],
                "context": r["Target"],
                "previous": r.get("Previous", ""),
                "next": r.get("Next", ""),
                "language": r["Language"],
                "setting": "dev",
                "label": label,
            })
    return rows

def load_train():
    """Return list of {id, mwe, context, label} from train splits (both zero/one-shot)."""
    rows = []
    for rel in ["Data/train_zero_shot.csv", "Data/train_one_shot.csv"]:
        p = REPO / rel
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append({
                    "id": r["DataID"],
                    "mwe": r["MWE"],
                    "context": r["Target"],
                    "previous": r.get("Previous", ""),
                    "next": r.get("Next", ""),
                    "language": r["Language"],
                    "setting": r.get("Setting", ""),
                    "label": "i" if r["Label"].strip() == "1" else "l",
                })
    return rows

def load_dev_gold():
    """Return dict DataID -> label for dev."""
    gold = {}
    with open(REPO / "Data/dev_gold.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gold[r["DataID"]] = "i" if r["Label"].strip() == "1" else "l"
    return gold

def load_one_shot_pool():
    """Return dict MWE -> list of {pie, context, label} for few-shot prefix. Source: train_one_shot.csv (1 i + 1 l per MWE)."""
    pool = {}
    with open(REPO / "Data/train_one_shot.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            mwe = r["MWE"]
            pool.setdefault(mwe, []).append({"pie": mwe, "context": r["Target"], "label": "i" if r["Label"].strip() == "1" else "l"})
    return pool

def load_test():
    """Return blind test rows (no labels) — 2342 rows across EN/PT/GL."""
    rows = []
    with open(REPO / "TestData/test.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "id": r["ID"],
                "mwe": r["MWE"],
                "context": r["Target"],
                "previous": r.get("Previous", ""),
                "next": r.get("Next", ""),
                "language": r["Language"],
            })
    return rows

def load_eval_table():
    """Return eval.csv rows (762). No gold labels are released for this split (Codabench submission only)."""
    rows = []
    with open(REPO / "Data/eval.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "id": r["ID"],
                "mwe": r["MWE"],
                "context": r["Target"],
                "language": r["Language"],
            })
    return rows
