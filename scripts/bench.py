#!/usr/bin/env python3
"""Benchmark di concorrenza per vLLM (qwen3.6-35b-a3b INT4 W4A16 + MTP).

Stesse colonne e stessa metodologia di ~/muse-glimmer/bench-concurrency.py, così
i numeri sono confrontabili direttamente con quelli di Muse Glimmer. Differenze:
vLLM non manda il blocco `timings` di llama.cpp, quindi il decode puro e
l'accettazione dello speculative decoding si leggono da /metrics (Prometheus)
campionato prima e dopo ogni livello.
"""
import argparse
import json
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

BASE = "http://localhost:8080"
MODEL = "qwen3.6-35b-a3b"

WORDS = (
    "sistema archivio modulo processo valore indice segnale memoria "
    "registro parametro sequenza risultato contesto vettore matrice soglia "
    "nodo grafo percorso livello finestra blocco chiave record campo tabella "
    "riga colonna oggetto istanza metodo funzione variabile costante"
).split()


def make_prompt(target_tokens: int, nonce: int) -> str:
    """Prompt di ~target_tokens token, unico per nonce (invalida il prefix cache)."""
    n_words = max(4, int(target_tokens / 1.4))
    body = " ".join(WORDS[(nonce * 7 + i) % len(WORDS)] for i in range(n_words))
    return (
        f"[sessione {nonce:08d}] Di seguito un elenco di termini tecnici:\n"
        f"{body}\n\nRiassumi in una frase di cosa tratta l'elenco."
    )


def metrics() -> dict:
    """Contatori cumulativi di vLLM che ci servono, letti da /metrics."""
    wanted = {
        "vllm:spec_decode_num_draft_tokens_total": "draft_n",
        "vllm:spec_decode_num_accepted_tokens_total": "draft_acc",
        "vllm:generation_tokens_total": "gen_tok",
        "vllm:prompt_tokens_total": "prompt_tok",
    }
    out = {v: 0.0 for v in wanted.values()}
    try:
        text = requests.get(f"{BASE}/metrics", timeout=10).text
    except Exception:
        return out
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        name = line.split("{")[0].split(" ")[0]
        key = wanted.get(name)
        if key:
            m = re.search(r"([0-9.eE+-]+)\s*$", line)
            if m:
                out[key] += float(m.group(1))
    return out


def one_request(idx: int, prompt_tokens: int, max_tokens: int, temp: float,
                effort: str) -> dict:
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": make_prompt(prompt_tokens, idx)}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if effort:
        payload["chat_template_kwargs"] = {"reasoning_effort": effort}

    t0 = time.perf_counter()
    ttft = None
    usage = None
    n_events = 0
    try:
        r = requests.post(f"{BASE}/v1/chat/completions", json=payload,
                          stream=True, timeout=900)
        r.raise_for_status()
        for raw in r.iter_lines():
            if not raw or not raw.startswith(b"data: "):
                continue
            chunk = raw[6:]
            if chunk == b"[DONE]":
                break
            obj = json.loads(chunk)
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                # Questa build manda il pensiero come `reasoning`; altre build e
                # llama.cpp usano `reasoning_content`. Contiamo entrambi.
                if (delta.get("content") or delta.get("reasoning")
                        or delta.get("reasoning_content")):
                    n_events += 1
                    if ttft is None:
                        ttft = time.perf_counter() - t0
            if obj.get("usage"):
                usage = obj["usage"]
    except Exception as exc:  # una richiesta fallita non deve uccidere il run
        return {"idx": idx, "error": f"{type(exc).__name__}: {exc}"}
    wall = time.perf_counter() - t0

    return {
        "idx": idx,
        "wall_s": wall,
        "ttft_s": ttft,
        "in_tok": (usage or {}).get("prompt_tokens") or 0,
        "out_tok": (usage or {}).get("completion_tokens") or n_events,
        # Token dopo il primo, divisi per il tempo dopo il primo: il decode al
        # netto del prefill. Va contato in TOKEN (usage), non in eventi SSE: con
        # l'MTP un singolo chunk ne trasporta più di uno e gli eventi
        # sottostimano il throughput di un fattore ~3.
        "decode_tps": (((usage or {}).get("completion_tokens") or n_events)
                       / (wall - ttft)) if (ttft and wall > ttft) else None,
    }


def pct(vals, p):
    if not vals:
        return None
    vals = sorted(vals)
    k = (len(vals) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


def run_level(conc: int, prompt_tokens: int, max_tokens: int, temp: float,
              effort: str, seed: int) -> dict:
    m0 = metrics()
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=conc) as pool:
        futures = [
            pool.submit(one_request, seed + i, prompt_tokens, max_tokens, temp, effort)
            for i in range(conc)
        ]
        results = [f.result() for f in futures]
    wall = time.perf_counter() - t0
    m1 = metrics()

    ok = [r for r in results if "error" not in r]
    errs = [r for r in results if "error" in r]
    tot_out = sum(r["out_tok"] for r in ok)
    tot_in = sum(r["in_tok"] for r in ok)
    ttfts = [r["ttft_s"] for r in ok if r["ttft_s"] is not None]
    per_user = [r["out_tok"] / r["wall_s"] for r in ok if r["wall_s"] > 0]
    decodes = [r["decode_tps"] for r in ok if r["decode_tps"]]

    d_n = m1["draft_n"] - m0["draft_n"]
    d_a = m1["draft_acc"] - m0["draft_acc"]

    return {
        "conc": conc,
        "wall_s": wall,
        "ok": len(ok),
        "errors": errs,
        "out_tok": tot_out,
        "in_tok": tot_in,
        "agg_out_tps": tot_out / wall if wall else 0,
        "per_user_tps_mean": statistics.mean(per_user) if per_user else 0,
        "decode_tps_mean": statistics.mean(decodes) if decodes else 0,
        "ttft_p50": pct(ttfts, 50),
        "ttft_p95": pct(ttfts, 95),
        "e2e_p50": pct([r["wall_s"] for r in ok], 50),
        "e2e_p95": pct([r["wall_s"] for r in ok], 95),
        "draft_n": d_n,
        "draft_acc_rate": (d_a / d_n) if d_n else None,
    }


def fmt(v, nd=1, dash="—"):
    return dash if v is None else f"{v:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="1,2,4,8,16")
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--effort", default="medium",
                    help="reasoning_effort: low|medium|xhigh (vuoto = default del modello)")
    ap.add_argument("--label", default="")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    levels = [int(x) for x in args.levels.split(",")]
    print(f"# bench {args.label}  prompt~{args.prompt_tokens}tok  "
          f"max_tokens={args.max_tokens}  temp={args.temp}  effort={args.effort or 'default'}",
          flush=True)
    hdr = (f"{'conc':>4} {'wall_s':>7} {'agg_tps':>8} {'user_tps':>9} "
           f"{'decode':>7} {'ttft_p50':>9} {'ttft_p95':>9} "
           f"{'e2e_p95':>8} {'out_tok':>8} {'draft%':>7}")
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    all_rows = []
    seed = 1000
    for lv in levels:
        row = run_level(lv, args.prompt_tokens, args.max_tokens, args.temp,
                        args.effort, seed)
        seed += lv * 13 + 1  # nonce sempre nuovi -> nessun cache hit
        all_rows.append(row)
        dr = row["draft_acc_rate"]
        print(f"{row['conc']:>4} {fmt(row['wall_s'],2):>7} "
              f"{fmt(row['agg_out_tps']):>8} {fmt(row['per_user_tps_mean']):>9} "
              f"{fmt(row['decode_tps_mean']):>7} {fmt(row['ttft_p50'],2):>9} "
              f"{fmt(row['ttft_p95'],2):>9} "
              f"{fmt(row['e2e_p95'],2):>8} {row['out_tok']:>8} "
              f"{(fmt(dr*100,1) if dr is not None else '—'):>7}", flush=True)
        if row["errors"]:
            print(f"     ! {len(row['errors'])} errori: "
                  f"{row['errors'][0]['error'][:120]}", flush=True)
        time.sleep(2)  # lascia svuotare la coda tra i livelli

    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump(all_rows, fh, indent=2, default=str)
        print(f"\n# json -> {args.json_out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
