# Benchmarks

Every performance claim in this repository comes from `scripts/bench.py` on the
machine below, with the raw JSON committed under [`results/`](../results/). If a
number in the docs is not backed by a file there, treat it as a bug and open an
issue.

## Reference machine

| | |
|---|---|
| GPU | Radeon AI PRO R9700, 32 GB, gfx1201 (RDNA4) |
| Host | Ryzen AI 9 HX 370 (Strix Halo), second GPU: 890M iGPU (gfx1150) |
| GPU link | **PCIe x4**, 16 GT/s, ~7.9 GB/s — via OCuLink |
| Driver | `amdgpu` kernel driver only; no host ROCm userspace |
| Image | `kyuz0/vllm-therock-gfx1201:rocm7.14.0-torch2.11.0-vllm0.27.1` |
| Date of measurements | 18 August 2026 |

The x4 link matters for start-up time (24 GB of weights to move), not for
inference. It does not affect any figure below.

## Method

```bash
python3 scripts/bench.py --levels 1,4,16 --prompt-tokens 512 \
  --max-tokens 200 --effort medium --label "what changed"
```

- **Warm-up first.** Two throwaway requests before measuring. The first pass
  after start-up pays kernel autotuning and inflates TTFT by ~10×; measuring cold
  produces numbers that look like a regression and are not.
- **Unique prompts.** Each request embeds a session nonce so the prefix cache
  never hits. A cached prefill would turn a decode benchmark into a lie.
- **Tokens, not SSE events.** Throughput is computed from `usage.completion_tokens`,
  not from the number of streamed chunks. With MTP one chunk can carry several
  tokens, and counting events understates throughput by roughly 3×. This is the
  single easiest way to get these measurements wrong.
- **Draft acceptance from `/metrics`.** Prometheus counters are sampled before and
  after each concurrency level, so the acceptance rate is per-level, not
  cumulative.
- **`decode` column** excludes prefill: tokens after the first, divided by time
  after the first.

## Results

### Shipped configuration — MoE + MTP, 4 slots, util 0.96

[`results/bench-moe-mtp-4seq.json`](../results/bench-moe-mtp-4seq.json)

| conc | wall s | agg tok/s | per-user tok/s | decode tok/s | TTFT p50 | draft acc. |
|---|---|---|---|---|---|---|
| 1 | 2.83 | **70.6** | 70.6 | 82.1 | 0.40 | 70.3% |
| 4 | 4.93 | **162.4** | 42.0 | 58.3 | 1.38 | 77.4% |

### Same model, MTP off, 16 slots, util 0.92

[`results/bench-moe-senza-mtp.json`](../results/bench-moe-senza-mtp.json)

| conc | wall s | agg tok/s | per-user tok/s | decode tok/s | TTFT p50 |
|---|---|---|---|---|---|
| 1 | 12.75 | 15.7 | 15.7 | 16.4 | 0.54 |
| 4 | 14.81 | 54.0 | 13.5 | 13.8 | 0.32 |
| 16 | 21.44 | **149.3** | 9.4 | 11.1 | 3.22 |

### Reading the two together

| | single-stream | 16 concurrent |
|---|---|---|
| MTP on, 4 slots | **70.6** | not available (slots capped at 4) |
| MTP off, 16 slots | 15.7 | **149.3** |

**MTP is worth 4.5× on latency and nothing on aggregate throughput.** The two
rows are not a ranking, they are two operating points. Pick by workload:
interactive single user → MTP on; several concurrent clients → MTP off.

## Cross-configuration context

Measured with the same script and method on the same or reference hardware. The
dense 27B figures come from
[`qwen38-27b-r9700`](https://github.com/n3xtgentech/qwen38-27b-r9700), the 5090
figures from [`qwen38-27b-5090`](https://github.com/n3xtgentech/qwen38-27b-5090).

| Setup | slots | conc 1 | conc 4 | conc 16 | context |
|---|---|---|---|---|---|
| Dense 27B, official image, no MTP | 16 | 6.3 | 23.4 | 70.0 | 131k |
| Dense 27B, community image, no MTP | 16 | 11.9 | 36.5 | 79.4 | 98k |
| Dense 27B, official + MTP | 4 | 17.2 | 50.7 | 55.4 | 98k |
| Dense 27B, community + MTP | 4 | 36.7 | 74.5 | 71.6 | 98k |
| **MoE 35B-A3B + MTP** | **4** | **70.6** | **162.4** | — | **131k** |
| MoE 35B-A3B, no MTP | 16 | 15.7 | 54.0 | 149.3 | 131k |
| *RTX 5090, NVFP4 + MTP* | *16* | *130.2* | *461.4* | *791.0* | *131k* |

Two things this table shows that are easy to miss:

**The levers multiply on the dense model.** 6.3 × 2.8 (MTP) × 2.1 (kernel) = 36.7.
The gap to the 5090 went from 20× to 3.5× through kernel and drafting work alone.

**Then changing model shape beat all of it.** 36.7 → 70.6 with no kernel work,
because the MoE activates 3B weights instead of 27B and the dequantization cost
is per weight. Against the 5090 the remaining gap is 1.8×.

## Independent figures, for calibration

Aggregate throughput measured on the same card by
[`kyuz0/amd-r9700-vllm-toolboxes`](https://github.com/kyuz0/amd-r9700-vllm-toolboxes).
**Their methodology, not ours** — not directly comparable to the tables above, but
it confirms the shape of the finding.

| Model | On disk | Active weights | tok/s |
|---|---|---|---|
| `Qwen/Qwen3.5-9B` **bf16** | 19.3 GB | 9B dense | **1580** |
| `cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit` | 17.2 GB | **4B** | **730** |
| `cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit` | 25.0 GB | **3B** | 344–395 |
| `cyankiwi/Qwen3.6-27B-AWQ-INT4` | 21.0 GB | 27B dense | 355 |
| `google/gemma-4-31B-it-AWQ-4bit` | — | 31B dense | 232–330 |

The bf16 row is the important one: a 9B model in a *native* format outruns
everything 4-bit by 2–4×, on a card where 4-bit is emulated. If a model fits in
bf16 or fp8 on this hardware, that beats quantizing a bigger one.

## Reproducing

```bash
make up && make health
make bench                    # the shipped configuration
./scripts/compare-configs.sh  # sweeps configurations, ~15 min per point
```

`compare-configs.sh` rewrites `.env`, recreates the container, waits for
`/health`, warms up, measures, and restores `.env` on exit — including on
Ctrl-C. It distinguishes a slow start from a crash-loop by watching the restart
counter and grepping for fatal log lines, which matters because
`restart: unless-stopped` otherwise keeps a dying container in `running` state
forever.

One caveat learned the hard way: each run must start from a **clean** `.env`. An
earlier sweep silently inherited `MAX_MODEL_LEN=98304` and `GPU_MEM_UTIL=0.94`
from the previous configuration and attributed the difference to the image. The
script now re-copies the pristine `.env` before every point.
