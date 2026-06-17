#!/usr/bin/env python3
"""
NVIDIA LLM Endpoint Performance Benchmark (v3)
Supports testing all models from the API.
Usage: 
  python3 test_nvidia.py          # Test models from .env
  python3 test_nvidia.py --all    # Test ALL available NVIDIA models
  python3 test_nvidia.py --limit 5 # Test first 5 models
"""

import os
import time
import requests
import argparse
import sys

# ── Arguments ───────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="NVIDIA LLM Benchmark")
parser.add_argument("--all", action="store_true", help="Test ALL models from NVIDIA API")
parser.add_argument("--limit", type=int, default=None, help="Limit number of models to test")
args, unknown = parser.parse_known_args()

# ── ANSI colours ────────────────────────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
DIM    = "\033[2m"
RESET  = "\033[0m"

# ── Parse .env ───────────────────────────────────────────────────────────────
env_path = "/root/JobPIlot/backend/.env"
api_key  = ""
base_url = "https://integrate.api.nvidia.com/v1"
models_to_test = []
seen = set()

if os.path.exists(env_path):
    with open(env_path, "r") as f:
        for line in f:
            line = line.strip()
            if line.startswith("NVIDIA_API_KEY="):
                api_key = line.split("=", 1)[1]
            elif line.startswith("NVIDIA_BASE_URL="):
                base_url = line.split("=", 1)[1]
            elif line.startswith("NVIDIA_") and "MODEL=" in line:
                model_id = line.split("=", 1)[1].strip()
                if model_id and model_id not in seen:
                    models_to_test.append(model_id)
                    seen.add(model_id)

# ── Fetch ALL models if requested ───────────────────────────────────────────
if args.all:
    print(f"{DIM}Fetching full model list from NVIDIA API...{RESET}")
    try:
        r = requests.get(f"{base_url}/models", headers={"Authorization": f"Bearer {api_key}"})
        if r.status_code == 200:
            all_models = [m["id"] for m in r.json().get("data", [])]
            # Prioritize models already in .env, then add the rest
            for m in sorted(all_models):
                if m not in seen:
                    models_to_test.append(m)
                    seen.add(m)
        else:
            print(f"{RED}Failed to fetch models: {r.status_code}{RESET}")
    except Exception as e:
        print(f"{RED}Error fetching models: {e}{RESET}")

if args.limit:
    models_to_test = models_to_test[:args.limit]

TIMEOUT = 60  # seconds

# ── Build model-specific payload extras ─────────────────────────────────────
def build_payload(model: str) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Write a short haiku about coding."}],
        "max_tokens": 32, # Fast test
        "temperature": 0.7,
    }
    m = model.lower()
    if "kimi"     in m: payload["chat_template_kwargs"] = {"thinking": True}
    elif "gemma"  in m: payload["chat_template_kwargs"] = {"enable_thinking": True}
    elif "glm"    in m: payload["chat_template_kwargs"] = {"enable_thinking": True, "clear_thinking": False}
    elif "coder"  in m: payload["chat_template_kwargs"] = {"thinking": False}
    elif "qwen"   in m: payload["chat_template_kwargs"] = {"enable_thinking": True}
    elif "mistral" in m: payload["reasoning_effort"] = "high"
    elif "flash"  in m: payload["chat_template_kwargs"] = {"thinking": True, "reasoning_effort": "high"}
    elif "deepseek" in m: payload["chat_template_kwargs"] = {"thinking": False}
    elif "phi"    in m: payload["chat_template_kwargs"] = {"thinking": False}
    elif "minimax" in m: payload["chat_template_kwargs"] = {"thinking": False}
    elif "nemotron" in m:
        payload["chat_template_kwargs"] = {"enable_thinking": True}
        payload["reasoning_budget"] = 16384
    return payload

# ── Run benchmarks ───────────────────────────────────────────────────────────
HEADERS = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
endpoint = base_url.rstrip("/") + "/chat/completions"
results  = []

print(f"\n{BOLD}{CYAN}🚀 NVIDIA LLM Benchmark ({'Full' if args.all else 'Configured'}{' - Limit '+str(args.limit) if args.limit else ''}){RESET}")
print(f"{DIM}Base URL : {base_url}")
print(f"Models   : {len(models_to_test)}{RESET}\n")

for i, model in enumerate(models_to_test, 1):
    if i > 1:
        time.sleep(2) # Prevent 429
        
    print(f"  [{i:02d}/{len(models_to_test):02d}] Testing {CYAN}{model}{RESET} ...", end=" ", flush=True)

    payload    = build_payload(model)
    start_time = time.time()
    try:
        resp = requests.post(endpoint, headers=HEADERS, json=payload, timeout=TIMEOUT)
        elapsed = time.time() - start_time

        if resp.status_code == 200:
            data       = resp.json()
            usage      = data.get("usage", {})
            out_tokens = usage.get("completion_tokens", 0)
            tps        = out_tokens / elapsed if elapsed > 0 else 0
            results.append({
                "model": model, "status": "✅ OK",
                "time": elapsed, "tps": tps,
                "out_tokens": out_tokens,
                "error": "",
            })
            print(f"{GREEN}✅  {elapsed:.2f}s  {tps:.1f} tok/s{RESET}")
        else:
            err_msg = resp.text
            try:
                err_msg = resp.json().get("error", {}).get("message", resp.text)
            except:
                pass
            results.append({
                "model": model, "status": "❌ FAIL",
                "time": elapsed, "tps": 0,
                "error": f"HTTP {resp.status_code}: {err_msg}",
            })
            print(f"{RED}❌ {resp.status_code}{RESET}")
    except Exception as e:
        results.append({
            "model": model, "status": "💥 ERR",
            "time": 0, "tps": 0,
            "error": str(e),
        })
        print(f"{RED}💥 ERR{RESET}")

# ── Summary ──────────────────────────────────────────────────────────────────
print(f"\n{BOLD}{CYAN}{'━'*120}{RESET}")
print(f"{BOLD}{'Model':<55} {'Status':<10} {'Speed':<10} {'Error'}{RESET}")
print(f"{CYAN}{'━'*120}{RESET}")

for r in sorted(results, key=lambda x: (-x["tps"], x["status"] != "✅ OK")):
    color = GREEN if r["status"] == "✅ OK" else RED
    err = r["error"][:50] + "..." if len(r["error"]) > 50 else r["error"]
    print(f"{r['model']:<55} {color}{r['status']:<10}{RESET} {r['tps']:<10.1f} {DIM}{err}{RESET}")

print(f"{CYAN}{'━'*120}{RESET}\n")