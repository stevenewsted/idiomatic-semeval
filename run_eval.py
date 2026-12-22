"""
Idiomaticity eval runner — EnMaaS + LM Studio (local) via OpenAI-compat.
Usage:
  python run_eval.py --model google-bert/bert-base-uncased --limit 50
  python run_eval.py --all --limit 100
  python run_eval.py --model mlx-community/gemma-3-12b-it-qat-4bit --provider lmstudio --limit 100
"""
import argparse, json, os, time, yaml, sys
from datetime import datetime, timezone
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).parent
import eval as harness
try:
    import semeval_loader
    HAS_SEMEVAL = True
except ImportError:
    HAS_SEMEVAL = False
try:
    import openai
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False
try:
    import lmstudio_provider
    HAS_LMSTUDIO = True
except ImportError:
    HAS_LMSTUDIO = False

REASONING_BUDGET = 4096

def _get_client(provider: str, model_id: str | None = None):
    if provider == "lmstudio":
        cfg = lmstudio_provider.get_lmstudio_config()
        return openai.OpenAI(base_url=cfg["baseUrl"], api_key=cfg["apiKey"] or "lm-studio"), 256
    cfg = load_config()
    import subprocess
    providers = cfg.get("providers", cfg)
    # Single "enmaas" provider (2026-12-11): gateway exposes OpenAI-compat wire for all models
    target_provider = None
    if model_id:
        for pname, pval in providers.items():
            if any(m.get("id")==model_id for m in pval.get("models",[])):
                target_provider = pname
                break
    enmaas = providers.get(target_provider) if target_provider else providers.get("enmaas")
    api_key = enmaas.get("apiKey","")
    if isinstance(api_key, str) and api_key.startswith("!"):
        api_key = subprocess.run(api_key[1:], shell=True, capture_output=True, text=True).stdout.strip()
    model_cfg = next((m for m in enmaas.get("models", []) if m and m.get("id") == model_id), {}) if model_id else {}
    is_reasoning = bool(model_cfg.get("reasoning")) or model_id.startswith("claude-opus-5") or "inkling" in model_id.lower()
    # opus-5 thinking fills 16 tokens before text begins
    budget = 512 if model_id.startswith("claude-opus-5") else (REASONING_BUDGET if is_reasoning else 16)
    return openai.OpenAI(base_url=enmaas["baseUrl"], api_key=api_key), budget

def load_config():
    with open(os.path.expanduser("~/.omp/agent/models.yml")) as f:
        return yaml.safe_load(f)

def load_models():
    with open(ROOT / "models.yaml") as f:
        return yaml.safe_load(f)["models"]

def get_slice(limit=100, language="EN", split="dev"):
    if HAS_SEMEVAL:
        try:
            rows = semeval_loader.load_dev() if split == "dev" else semeval_loader.load_train()
            if language and language != "all":
                rows = [r for r in rows if r["language"] == language]
            sl = rows[:limit] if limit else rows
            if limit is None or len(sl) == limit:
                return sl
            print(f"SemEval {split} has only {len(sl)} rows for language={language}", file=sys.stderr)
            return sl
        except Exception as e:
            print(f"SemEval load failed: {e}", file=sys.stderr)
    synth = []
    pies = [
        ("break the ice", True, "She told a joke to break the ice at the meeting."),
        ("break the ice", False, "Workers used pickaxes to break the ice on the lake."),
        ("spill the beans", True, "He finally spilled the beans about the surprise party."),
        ("spill the beans", False, "She accidentally spilled the beans onto the kitchen floor."),
        ("hit the road", True, "We need to hit the road before traffic gets bad."),
        ("hit the road", False, "The crew had to hit the road surface to test its hardness."),
        ("piece of cake", True, "The exam was a piece of cake for her."),
        ("piece of cake", False, "He left a piece of cake on the counter."),
        ("under the weather", True, "I'm feeling a bit under the weather today."),
        ("under the weather", False, "The balloon drifted under the weather front."),
    ]
    for i, (mwe, idiom, ctx) in enumerate(pies):
        synth.append({"mwe": mwe, "context": ctx, "label": "i" if idiom else "l", "id": f"synth-{i}"})
    return (synth * ((limit // len(synth)) + 1))[:limit]

def _call_anthropic(model_id, prompt, max_tokens=256, use_system_prompt=False):
    import yaml, pathlib, subprocess, json, ssl, urllib.request
    cfg=yaml.safe_load(open(str(pathlib.Path("~/.omp/agent/models.yml").expanduser())))
    cc=(cfg.get("providers") or {}).get("enmaas", {})
    key_raw=cc.get("apiKey","")
    key=subprocess.run(key_raw[1:], shell=True, capture_output=True, text=True).stdout.strip() if key_raw.startswith("!") else key_raw
    base=cc.get("baseUrl","")
    ctx=ssl.create_default_context(); ctx.check_hostname=False; ctx.verify_mode=ssl.CERT_NONE
    payload={"model":model_id,"max_tokens":max_tokens,"messages":[{"role":"user","content":prompt}]}
    if use_system_prompt:
        payload["system"] = harness.SYSTEM_PROMPT_STRICT
    data=json.dumps(payload).encode()
    req=urllib.request.Request(f"{base}/messages", data=data, headers={"Content-Type":"application/json","x-api-key":key,"anthropic-version":"2023-06-01"})
    with urllib.request.urlopen(req, context=ctx, timeout=60) as r:
        body=json.loads(r.read())
    # Handle extended thinking: content may be [{"type":"thinking"}, {"type":"text","text":"l"}]
    content = body.get("content", [])
    raw = None
    for block in content:
        if block.get("type") == "text" and block.get("text"):
            raw = block["text"]
            break
    if not raw and content:
        raw = content[0].get("text") if content[0].get("type")=="text" else None
    fr = body.get("stop_reason")
    return harness.normalize_prediction(raw) if raw else None, raw, fr

def call_model(client, model_id, prompt, max_tokens=256, temperature=0, use_system_prompt=False):
    # Claude models route via Anthropic native (not OpenAI compat)
    if model_id.startswith("claude-"):
        return _call_anthropic(model_id, prompt, max_tokens=max_tokens, use_system_prompt=use_system_prompt)
    msgs = []
    if use_system_prompt:
        msgs.append({"role": "system", "content": harness.SYSTEM_PROMPT_STRICT})
    msgs.append({"role": "user", "content": prompt})
    resp = client.chat.completions.create(
        model=model_id, messages=msgs,
        max_tokens=max_tokens, temperature=temperature)
    raw = None
    try: raw = resp.choices[0].message.content
    except: pass
    return harness.normalize_prediction(raw) if raw else None, raw, getattr(resp.choices[0], 'finish_reason', None)

def run_one(model_id, limit=100, language="EN", delay=0.15, provider: str | None = None, few_shot: bool = False, window: str = "target", split="dev", run_id: str | None = None, temperature=0):
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if provider is None:
        for m in load_models():
            if m.get("id") == model_id:
                provider = m.get("provider", "enmaas")
                break
        provider = provider or "enmaas"
    # Throttle enmaas more than lmstudio to avoid gateway rate limits
    if provider == "enmaas" and delay < 0.6:
        delay = 0.6
    client, max_tokens = _get_client(provider, model_id)
    rows = get_slice(limit=limit, language=language, split=split)
    predictions, golds, records = [], [], []
    one_shot_pool = semeval_loader.load_one_shot_pool() if few_shot else None
    def _context(r):
        if window == "triple":
            parts = [r.get("previous",""), r["context"], r.get("next","")]
            return " ".join(p for p in parts if p and p.strip())
        return r["context"]
    def _call_with_retry(prompt):
        last_err = None
        for attempt in range(3):
            try:
                return call_model(client, model_id, prompt, max_tokens=max_tokens, temperature=temperature, use_system_prompt=(provider=="lmstudio"))
            except Exception as e:
                last_err = e
                # Retry on rate-limit / transient gateway errors
                if "429" in str(e) or "503" in str(e) or "overloaded" in str(e).lower() or "rate" in str(e).lower():
                    wait = (attempt + 1) * delay * 2
                    print(f"  retry {attempt+1}/3 after {wait:.1f}s: {e}", file=sys.stderr)
                    time.sleep(wait)
                    continue
                raise
        raise last_err
    for r in rows:
        ctx = _context(r)
        shots = one_shot_pool.get(r["mwe"]) if one_shot_pool and r["mwe"] in one_shot_pool else None
        prompt = harness.build_prompt(r["mwe"], ctx, few_shot_examples=shots)
        norm, raw, fr = _call_with_retry(prompt)
        pred = norm if norm else "INVALID"
        predictions.append(pred if pred in ("i", "l") else "INVALID")
        golds.append(r["label"])
        records.append({"id": r["id"], "mwe": r["mwe"], "context": r["context"], "gold": r["label"], "prompt": prompt, "raw": raw, "pred": pred, "finish_reason": fr})
        if delay: time.sleep(delay)
    # Lenient: try to rescue verbose/wordy outputs
    lenient_preds = [harness.normalize_lenient(raw) or "INVALID" if raw else "INVALID" for raw in [r["raw"] for r in records]]
    # For scoring: strict uses raw predictions; lenient uses rescued ones; fall back to opposite on INVALID (penalize invalid)
    strict_preds = [p if p in ("i","l") else ("l" if g=="i" else "i") for p,g in zip(predictions, golds)]
    lenient_strict = [p if p in ("i","l") else ("l" if g=="i" else "i") for p,g in zip(lenient_preds, golds)]
    combined = harness.evaluate_both(strict_preds, lenient_strict, golds)
    res = {"macro_f1": combined["macro_f1"], "macro_f1_lenient": combined["macro_f1_lenient"], "n": combined["n"], "n_valid": combined["n_valid"]}
    valid_rate = sum(1 for p in predictions if p in ("i","l")) / len(predictions) if predictions else 0
    lenient_valid = combined["valid_rate_lenient"]
    res_lenient_f1 = combined["macro_f1_lenient"]
    dataset = f"semeval-{split}-{language}-{limit or len(rows)}" if HAS_SEMEVAL else f"synthetic-{limit}"
    out = {"model": model_id, "dataset": dataset, "split": split, "language": language, "n_requested": limit,
           "macro_f1": res["macro_f1"], "macro_f1_lenient": res_lenient_f1, "valid_rate": valid_rate, "valid_rate_lenient": lenient_valid,
           "n": res["n"], "n_valid": sum(1 for p in predictions if p in ("i","l")), "n_valid_lenient": combined["n_valid_lenient"],
           "predictions": records, "provider": provider,
           "run_id": run_id, "temperature": temperature, "few_shot": few_shot, "window": window,
           "timestamp": datetime.now(timezone.utc).isoformat()}
    slug = model_id.replace("/", "-").replace(":", "-")
    out_path = ROOT / "results" / f"{slug}-semeval-{split}-{language}-{limit or len(rows)}-{run_id}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f: json.dump(out, f, indent=2)
    print(f"{model_id} [{provider}] {out_path.name}: strict F1={out['macro_f1']:.4f} (valid {valid_rate:.2f}) lenient F1={res_lenient_f1:.4f} (valid {lenient_valid:.2f}) n={out['n']}")
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="single model id")
    ap.add_argument("--all", action="store_true", help="run all enabled models")
    ap.add_argument("--limit", type=int, default=100, help="rows to evaluate; 0 = full split")
    ap.add_argument("--split", default="dev", choices=["dev", "train"], help="Labeled local split (dev is joined with dev_gold)")
    ap.add_argument("--language", default="EN", help="EN, PT, or 'all' (dev has no GL)")
    ap.add_argument("--provider", help="override provider")
    ap.add_argument("--few-shot", action="store_true", help="use train_one_shot.csv 1-shot per MWE")
    ap.add_argument("--window", choices=["target","triple"], default="target", help="context window: target only or previous+target+next")
    ap.add_argument("--delay", type=float, default=0.15, help="seconds between API calls (enmaas auto-floors to 0.6)")
    ap.add_argument("--runs", type=int, default=1, help="repeat each run N times (each gets its own run_id/timestamp)")
    ap.add_argument("--temperature", type=float, default=0)
    args = ap.parse_args()
    limit = args.limit or None
    if args.all:
        models = [m for m in load_models() if m.get("enabled")]
    elif args.model:
        models = [{"id": args.model, "provider": args.provider}]
    else:
        ap.print_help(); sys.exit(0)
    for rep in range(args.runs):
        for m in models:
            try: run_one(m["id"], limit=limit, language=args.language, provider=m.get("provider") or args.provider, few_shot=args.few_shot, window=args.window, delay=args.delay, split=args.split, temperature=args.temperature)
            except Exception as e: print(f"{m['id']} FAILED: {e}", file=sys.stderr)
