"""
Encoder baseline (decision model) for SemEval 2022 Task 2A idiomaticity detection.

Fine-tunes a small encoder (default: bert-base-uncased) as binary classifier:
  Input:  "Expression: <MWE> Context: <target sentence>"
  Output: logits for {l, i} → argmax valid by construction (100% valid_rate vs LLMs).

Usage:
  python encoder_baseline.py --train          # fine-tune on SemEval train, save to ./checkpoints/encoder
  python encoder_baseline.py --eval           # evaluate saved checkpoint on the same n=20 slice as LLMs
  python encoder_baseline.py --train --eval   # both
  python encoder_baseline.py --model roberta-base --epochs 3

Comparison: outputs results/encoder-baseline-semeval-20.json with same schema as LLM runs
so you can table: macro_f1 / valid_rate side by side.
"""
import argparse, json, os
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from sklearn.metrics import f1_score
import semeval_loader
import eval as harness

DEFAULT_MODEL = "google-bert/bert-base-uncased"
CHECKPOINT = Path("checkpoints/encoder")
CHECKPOINT_BASE = Path("checkpoints/encoders")
RESULTS_DIR = Path("results")
EVAL_SLICE_N = 20
EVAL_SEED = 42

def _slug(model_id: str) -> str:
    return model_id.split("/")[-1].replace(":", "-")

def format_input(mwe: str, context: str) -> str:
    return f"Expression: {mwe} Context: {context}"

def build_datasets(tokenizer, max_length=128):
    train_rows = semeval_loader.load_train()
    # Map labels to 0=l, 1=i
    def encode(rows):
        texts = [format_input(r["mwe"], r["context"]) for r in rows]
        labels = [1 if r["label"] == "i" else 0 for r in rows]
        enc = tokenizer(texts, truncation=True, padding=True, max_length=max_length)
        enc["labels"] = labels
        return enc

    # Full train for fine-tuning
    train_enc = encode(train_rows)

    # Hold out 15% for validation (stratified-ish via seed shuffle)
    import random
    random.seed(EVAL_SEED)
    idx = list(range(len(train_rows)))
    random.shuffle(idx)
    split = int(0.85 * len(idx))
    train_idx, val_idx = idx[:split], idx[split:]
    train_split = [train_rows[i] for i in train_idx]
    val_split = [train_rows[i] for i in val_idx]

    class SemEvalDataset(torch.utils.data.Dataset):
        def __init__(self, enc):
            self.enc = enc
        def __len__(self): return len(self.enc["labels"])
        def __getitem__(self, i):
            return {k: torch.tensor(v[i]) for k, v in self.enc.items()}

    return (
        SemEvalDataset(encode(train_split)),
        SemEvalDataset(encode(val_split)),
        train_rows,  # for reference
    )

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(-1)
    # Macro F1 matching eval.py convention (pos_label 0 and 1 averaged)
    # Guard against single-class slices
    f1_0 = f1_score(labels, preds, pos_label=0, zero_division=0)
    f1_1 = f1_score(labels, preds, pos_label=1, zero_division=0)
    macro_f1 = (f1_0 + f1_1) / 2
    acc = (preds == labels).mean().item()
    return {"macro_f1": macro_f1, "accuracy": acc}

def train(model_name, epochs, lr, batch_size):
    ckpt = CHECKPOINT_BASE / _slug(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    train_ds, val_ds, _ = build_datasets(tokenizer)

    args = TrainingArguments(
        output_dir=str(ckpt),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        seed=EVAL_SEED,
        report_to="none",
        logging_steps=50,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds, compute_metrics=compute_metrics)
    trainer.train()
    trainer.save_model(str(ckpt))
    tokenizer.save_pretrained(str(ckpt))
    print(f"Saved to {ckpt}")

def evaluate(model_path=None, n=EVAL_SLICE_N):
    model_path = model_path or str(CHECKPOINT)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Same dev slice as LLM runs for direct comparison (labeled, clean benchmark)
    dev_rows = semeval_loader.load_dev()
    en_rows = [r for r in dev_rows if r["language"] == "EN"][:n]
    golds = [r["label"] for r in en_rows]
    gold_ids = [1 if g == "i" else 0 for g in golds]

    texts = [format_input(r["mwe"], r["context"]) for r in en_rows]
    preds = []
    raws = []
    with torch.no_grad():
        for t in texts:
            enc = tokenizer(t, truncation=True, padding=True, max_length=128, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            pred_id = int(logits.argmax(-1).item())
            preds.append("i" if pred_id == 1 else "l")
            raws.append(f"logits={logits.cpu().tolist()}")

    # Score via same harness as LLMs
    res = harness.evaluate(preds, golds)
    # Also compute lenient-equivalent (same here since valid_rate=1.0)
    print(f"Encoder baseline ({model_path}) on semeval-dev-EN-{n}:")
    print(f"  macro_f1={res['macro_f1']:.3f} valid_rate={res['valid_rate']:.2f} n={res['n']} n_valid={res['n_valid']}")

    # Write same schema as LLM results for easy tabling
    records = [
        {"id": r["id"], "mwe": r["mwe"], "context": r["context"], "gold": g, "pred": p, "raw": raw}
        for r, g, p, raw in zip(en_rows, golds, preds, raws)
    ]
    slug = _slug(model_path) if "/" in model_path else Path(model_path).name
    out = {
        "model": f"encoder:{slug}",
        "dataset": f"semeval-dev-EN-{n}",
        "split": "dev",
        "language": "EN",
        "macro_f1": res["macro_f1"],
        "valid_rate": res["valid_rate"],
        "n": res["n"],
        "n_valid": res["n_valid"],
        "predictions": records,
        "checkpoint": str(model_path),
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / f"encoder-{slug}-semeval-dev-EN-{n}-{run_id}.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {RESULTS_DIR / f'encoder-{slug}-semeval-dev-EN-{n}-{run_id}.json'}")

    # Also dump full LLM+encoder comparison table
    import glob
    print("\n--- LLM vs Encoder (dev, same slice) ---")
    rows = []
    for p in sorted(glob.glob(str(RESULTS_DIR / "*semeval-dev-*.json"))):
        with open(p) as f:
            j = json.load(f)
        rows.append((j["model"], j["macro_f1"], j["valid_rate"]))
    for m, f1, vr in sorted(rows, key=lambda x: -x[1]):
        marker = " <-- encoder" if "encoder" in m else ""
        print(f"  {m:45s} F1={f1:.3f} valid={vr:.2f}{marker}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true", help="fine-tune")
    ap.add_argument("--eval", action="store_true", help="evaluate saved checkpoint on n=20 slice")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="HF model id")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    g = ap.parse_args()
    if g.train:
        train(g.model, g.epochs, g.lr, g.batch_size)
    if g.eval:
        evaluate(n=20)
        evaluate(n=100)
    if not g.train and not g.eval:
        ap.print_help()
