"""LM Studio provider — OpenAI-compat, tokenMode: optional (no auth needed)."""
import json, os, urllib.request
from pathlib import Path

DEFAULT_BASES = ["http://localhost:1234/v1", "http://localhost:51697/v1"]

def _load_token(): return None

def get_lmstudio_config():
    token = None
    base = None
    for b in DEFAULT_BASES:
        try:
            req = urllib.request.Request(f"{b}/models")
            with urllib.request.urlopen(req, timeout=2) as r:
                if r.status == 200:
                    base = b
                    break
        except: pass
    return {"baseUrl": base or DEFAULT_BASES[0], "apiKey": "lm-studio", "token": None}

def list_models(base_url=None, api_key=None):
    cfg = get_lmstudio_config()
    base = base_url or cfg["baseUrl"]
    req = urllib.request.Request(f"{base}/models")
    with urllib.request.urlopen(req, timeout=5) as r:
        data = json.loads(r.read())
    return data.get("data", data.get("models", []))
