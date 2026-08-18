# Qwen3.6-35B-A3B on Radeon AI PRO R9700

[![ci](https://github.com/n3xtgentech/qwen36-moe-r9700/actions/workflows/ci.yml/badge.svg)](https://github.com/n3xtgentech/qwen36-moe-r9700/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A tuned **vLLM on ROCm** container serving **Qwen3.6-35B-A3B INT4 W4A16** — a
Mixture-of-Experts model with 35B total and ~3B active parameters per token — as
an OpenAI-compatible endpoint.

**70.6 tok/s single-stream on a 32 GB RDNA4 card.** That is 4.5× the same model
without speculative decoding, and 1.9× the dense Qwen3.8-27B on identical
hardware. Every number in this repository is measured on the machine described in
[docs/benchmarks.md](docs/benchmarks.md), with the raw JSON committed under
[`results/`](results/).

🇮🇹 [Versione italiana](README.it.md)

## What this is

Four files do the work: `docker-compose.yml` passes the GPU through, `.env`
holds every tunable, `entrypoint.sh` turns those into a `vllm serve` command line
and picks the right GPU, and `scripts/download-model.sh` fetches and verifies the
checkpoint. Nothing is baked into an image, so changing the tuning is a restart,
not a rebuild.

```bash
git clone https://github.com/n3xtgentech/qwen36-moe-r9700
cd qwen36-moe-r9700
cp .env.example .env      # then read it: the comments are the documentation
make download             # ~25.7 GB, resumable, with checkpoint verification
make pull && make up
make health
```

Requires the `amdgpu` kernel driver and Docker. **ROCm does not need to be
installed on the host** — the whole userspace stack lives in the image.

## Why a MoE on this GPU in particular

RDNA4 accelerates BF16/FP16, FP8 and INT8 natively — **not 4-bit**. Every 4-bit
weight is dequantized before the multiply, and **that cost is paid per weight,
not per token**. A model activating 3B weights instead of 27B pays roughly 9×
less dequantization per token.

This is not a tuning result, it is a change of shape. On the dense 27B we had
squeezed kernels and speculative decoding to 36.7 tok/s; swapping the model
almost doubled that with nothing else changed.

The MoE is also far cheaper in memory:

|  | 27B dense | 35B-A3B MoE |
|---|---|---|
| Layers | 64 (16 full + 48 DeltaNet) | 40 (10 full + 30 DeltaNet) |
| kv heads / head_dim | 4 / 256 | 2 / 256 |
| **KV per token (fp8)** | 32 KiB | **10 KiB** |
| **DeltaNet state per sequence** | ~144 MiB | **~63 MiB** |
| Experts | — | 256, 8 active per token |

## Why this checkpoint

`Avesed/Qwen3.6-35B-A3B-INT4-W4A16` (25.7 GB), chosen from five 4-bit variants by
inspecting **the weight index, not the config files**. The distinction was not
academic:

| Candidate | Format | Declares MTP excluded | MTP tensors **quantized in the weights** |
|---|---|---|---|
| `cyankiwi/…-AWQ-4bit` | native AWQ | no | — |
| `FenomAI/…-AWQ-4bit` | compressed-tensors | **yes** | **1,536** |
| `QuantTrio/…-AWQ` (most downloaded) | native AWQ | yes | — |
| `mattbucci/…-AWQ-CT`, `88plug/…-W4A16` | compressed-tensors | no | — |
| **`Avesed/…-INT4-W4A16`** | compressed-tensors | yes | **0** |

- **FenomAI claims the MTP head is preserved and ships 1,536 quantized MTP
  tensors.** The draft head would have started from degraded weights, silently
  losing the lever that is worth 4.5× here.
- **Native** AWQ checkpoints (not `compressed-tensors`) take a different kernel
  path from the one optimized in the community image.
- The chosen one has 19 MTP tensors, **zero quantized**, in a dedicated 1.6 GB
  `mtp.safetensors`, an intact vision tower, and `group_size 32` — the same as
  the dense 27B, so the RDNAHybrid kernel is guaranteed to accept it.

`scripts/download-model.sh` re-runs these checks on every download, and fails
loudly rather than serving a checkpoint whose draft head is quantized.

## Measured performance

`scripts/bench.py`, ~512-token prompts, 200 output tokens, after warm-up.
Full methodology and caveats in [docs/benchmarks.md](docs/benchmarks.md).

| Configuration | slots | conc 1 | conc 4 | conc 16 | context |
|---|---|---|---|---|---|
| MoE without MTP | 16 | 15.7 | 54.0 | **149.3** | 131k |
| **MoE + MTP ← shipped** | 4 | **70.6** | **162.4** | — | 131k |
| Dense 27B, its own best config | 4 | 36.7 | 74.5 | 71.6 | 98k |
| *RTX 5090 with native NVFP4 (reference)* | 16 | *130* | — | *~790* | *131k* |

Real-world check: 68.7 tok/s, working tool calls, MTP active (222 draft tokens,
145 accepted). KV pool 2.29 GiB → **178,895 tokens**, 1.36× concurrency at full
length, VRAM 29,353/32,624 MiB.

**Two configurations are useful, because none wins at everything:**

- **latency** (shipped): MTP on, 4 slots, util 0.96 → 70.6 tok/s for one user
- **throughput**: MTP off, 16 slots, util 0.92 → 149.3 tok/s aggregate at 16

Switching is one line of `.env` in either direction, documented in place.

## The constraint that governs everything: 32 GB

Every lever that makes this faster costs VRAM, and VRAM converts into either
slots or context. Every failure met while building this configuration was an
out-of-memory, never an incompatibility:

| Attempt | Error | Fix |
|---|---|---|
| MoE + MTP, 16 slots, util 0.92 | 0.03 GiB of KV available | 4 slots + util 0.96 |
| Dense 27B community image, 131k | KV 3.3 GiB, needed 4.16 | context 98k |
| Dense 27B community + MTP, 16 slots | KV 1.49 GiB, max ctx 25,600 | 4 slots |

The arithmetic to redo whenever you change something: **~63 MiB per slot**
(DeltaNet state), **~10 KiB per context token** (fp8 KV), **2.81 GiB** for the
MTP head, **~1.3 GiB** per 4 points of `GPU_MEM_UTIL`. Worked through in
[docs/tuning.md](docs/tuning.md).

## Installation

```bash
# 1. Checkpoint (~25.7 GB). Resumable, re-runnable, verifies the MTP head.
make download

# 2. Community vLLM image for gfx1201
make pull

# 3. Start (only one model can be in VRAM at a time — stop the others first)
make up

# 4. Verify
make health
make smoke
```

First start takes ~3.5 minutes: 24 GB over a PCIe x4 link, plus the Triton
kernels for the DeltaNet and MoE layers compiled at runtime. Later starts are
faster thanks to the persisted `cache/`.

## Configuration

Everything lives in `.env`, and the comments there carry the reasoning. The three
values that must be changed together:

```dotenv
MAX_MODEL_LEN=131072     # native limit is 262144; raising it costs the MTP head
MAX_NUM_SEQS=4           # 4 instead of 16 frees 12 × 63 MiB of DeltaNet state
GPU_MEM_UTIL=0.96        # verified with a real 87,533-token request
```

`GPU_MEM_UTIL=0.96` is aggressive on purpose and leaves little headroom. Lower it
and the 2.81 GiB MTP head stops loading; the server still starts, just 4.5×
slower. `make test` fails if these drift out of the documented range.

Two values you should review before exposing this anywhere: `API_KEY` ships empty
(no authentication) and `BIND_ADDR` ships as `0.0.0.0`. See [SECURITY.md](SECURITY.md).

## Behavioural differences vs Qwen3.8

Qwen3.6 controls reasoning with **`enable_thinking`** and the `/think`,
`/no_think` markers — **not with `reasoning_effort`**, which arrived with 3.8:

```jsonc
// on: the default
// off:
"chat_template_kwargs": {"enable_thinking": false}
```

`reasoning_effort` raises no error — the Qwen3.6 template does not contain it at
all, so it is silently ignored, and the `chat_template_compat.jinja` patch needed
by the 3.8 setup is **not needed here**. But reasoning is on/off, not four
levels: a client that used to modulate effort cannot.

`REASONING_PARSER=qwen3` and `TOOL_CALL_PARSER=qwen3_xml` are unchanged — staying
inside the Qwen family is the main reason this model was picked over
`gemma-4-26B-A4B`, which is faster on this card but needs a new template and new
parsers.

## Kernels actually in use

| Component | Kernel |
|---|---|
| MoE experts (most of the weights) | `CompressedTensorsWNA16MoEMethod` → `TritonWNA16Experts`, `TRITON` backend |
| Gated DeltaNet (30 layers) | `Triton/FLA GDN prefill kernel` |

Note the experts go through the **generic Triton MoE backend**, not a kernel
tuned for RDNA. The `RDNAHybridW4A16LinearKernel` that is worth 2.1× on the dense
27B acts on *linear* layers, which are a fraction of the weights here. **This
model's advantage comes from having fewer active weights, not from better
kernels** — so if an RDNA-tuned MoE kernel ever appears, there is headroom left.

## Tests

```bash
make lint              # shellcheck, yamllint, docker compose config
make test              # unit tests: no GPU, no weights, no ROCm
make test-integration  # against a running endpoint
python3 tests/_harness.py   # self-check with only the standard library
```

The unit suite runs `entrypoint.sh` for real against a stubbed `vllm` on `PATH`
and asserts on the argv it would have executed — so a misrouted flag fails in CI
rather than in production. It also fakes the KFD topology to prove GPU selection
picks the discrete R9700 and never the 890M iGPU, whatever order the kernel
enumerates them in. See [tests/](tests/).

## Repository layout

| Path | Role |
|---|---|
| `docker-compose.yml` | service, ROCm GPU passthrough, volumes, healthcheck |
| `.env.example` | every lever, with the memory arithmetic in comments |
| `entrypoint.sh` | GPU selection + `vllm serve` command assembly |
| `scripts/download-model.sh` | fetch and verify the checkpoint (MTP head included) |
| `scripts/bench.py` | concurrency benchmark, same columns as the sibling repos |
| `scripts/compare-configs.sh` | recreate the container across configurations and measure |
| `scripts/smoke-test.sh` | functional check of a running endpoint |
| `results/` | raw measurements behind every number in the docs |
| `docs/` | tuning rationale, benchmarks, troubleshooting |

## Related

Three sibling repositories, same structure, same benchmark methodology:

- [`qwen38-27b-r9700`](https://github.com/n3xtgentech/qwen38-27b-r9700) — dense Qwen3.8-27B on the same card; where the 2.1× kernel finding comes from
- [`qwen38-27b-5090`](https://github.com/n3xtgentech/qwen38-27b-5090) — the same model on an RTX 5090 with native NVFP4, the performance reference
- [`muse-glimmer-5090`](https://github.com/n3xtgentech/muse-glimmer-5090) — llama.cpp with vision and DFlash speculative decoding

## License

MIT — see [LICENSE](LICENSE).

Alessio Giustini <info@n3xtgentech.it> — Next Gen Technologies Italia,
[www.n3xtgentech.it](https://www.n3xtgentech.it)
