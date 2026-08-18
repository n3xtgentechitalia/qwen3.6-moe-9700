# Tuning rationale

Why each shipped value is what it is, and what breaks when you change it. Read
this before editing `.env` — the three context/concurrency values are coupled to
each other and to the MTP head, and changing one alone silently costs you 4.5× in
speed.

## The one fact that explains the whole configuration

RDNA4 has native acceleration for BF16/FP16, FP8 and INT8. **It has none for
4-bit.** Every 4-bit weight is dequantized to a supported type before the matrix
multiply.

That single fact produces every result in this repository:

- **4-bit saves VRAM, never compute.** Under load the card sits at 100% and
  3.15 GHz to produce 15.7 tok/s without drafting — it is dequantizing weights.
- **The cost is per weight, not per token.** So evaluating 4 candidate tokens per
  forward pass costs almost the same as evaluating one, which is why speculative
  decoding is worth 4.5× here against the typical 1.5–2× on Blackwell.
- **A MoE wins structurally.** Activating 3B weights instead of 27B pays ~9× less
  dequantization per token. That is why this repo exists alongside the dense
  27B one, and why the dense model's carefully tuned 36.7 tok/s loses to this
  model's 70.6 with no kernel work at all.

The corollary matters for capacity planning: from 1 to 16 concurrent requests the
dense model went from 6.3 to 70 tok/s — 11× the throughput for 16× the work. On
this card a dense 4-bit model is a batch machine, not a latency machine. The MoE
partly escapes that.

## Checkpoint selection

Five 4-bit variants of Qwen3.6-35B-A3B exist on the Hub. The choice was made by
reading `model.safetensors.index.json` and counting MTP tensors, because **the
config files lie by omission**: a checkpoint can declare the MTP head excluded
from quantization in `quantization_config.ignore` and still ship quantized MTP
weights.

| Candidate | Format | Declares MTP excluded | MTP tensors quantized |
|---|---|---|---|
| `cyankiwi/…-AWQ-4bit` | native AWQ | no | — |
| `FenomAI/…-AWQ-4bit` | compressed-tensors | yes | **1,536** |
| `QuantTrio/…-AWQ` | native AWQ | yes | — |
| `mattbucci/…-AWQ-CT` | compressed-tensors | no | — |
| `88plug/…-W4A16` | compressed-tensors | no | — |
| **`Avesed/…-INT4-W4A16`** | compressed-tensors | yes | **0** |

Two independent reasons to reject candidates:

1. **A quantized draft head is worthless and silent.** The MTP head predicts
   candidate tokens that the main model then verifies. From 4-bit weights its
   acceptance rate collapses, drafting stops paying for itself, and nothing in
   the logs says so — you simply get the un-drafted speed while believing
   drafting is on. `FenomAI` would have done exactly this.
2. **Native AWQ is a different kernel path.** The `RDNAHybridW4A16LinearKernel`
   in the community image implements the `compressed-tensors` W4A16 scheme.
   Native-AWQ checkpoints dispatch elsewhere and lose the optimization.

`group_size 32` was the tie-breaker among the survivors: it is the same group size
as the dense 27B checkpoint already known to work with this kernel, so acceptance
was certain rather than probable.

`scripts/download-model.sh` re-runs these checks after every download and prints
the verdict. It warns on stderr if the MTP head is quantized or absent, telling
you to clear `SPEC_CONFIG` rather than serve a degraded draft.

## The VRAM budget

32,624 MiB usable. This is the arithmetic that decides everything else.

| Item | Cost | Notes |
|---|---|---|
| INT4 weights + vision tower | ~24 GB | fixed |
| MTP head + draft buffers | **2.81 GiB** | 1.6 GB of it is weights — it contains MoE experts too |
| DeltaNet recurrent state | **~63 MiB per sequence** | independent of sequence *length* |
| KV cache, fp8 | **~10 KiB per token** | only 10 of 40 layers are full-attention |
| `GPU_MEM_UTIL` headroom | **~1.3 GiB per 4 points** | 0.92 → 0.96 buys ~1.27 GiB |

Compare with the dense 27B, which is why the MoE fits so much more comfortably:

| | 27B dense | 35B-A3B MoE |
|---|---|---|
| Layers | 64 | 40 |
| Full-attention layers | 16 | 10 |
| kv heads / head_dim | 4 / 256 | 2 / 256 |
| KV per token (fp8) | 32 KiB | 10 KiB |
| DeltaNet state per sequence | ~144 MiB | ~63 MiB |
| MTP head | 0.85 GB | 1.6 GB |

The MoE is cheaper everywhere except the MTP head, and on a 32 GB card with 24 GB
of weights that one exception is what forces the rest of the configuration.

## Why 4 slots, 131072 context and util 0.96

The measured failure: **16 slots at util 0.92 leaves 0.03 GiB of KV** — the MTP
head does not load. Two changes fix it, and both are needed:

```
16 slots → 4 slots     frees 12 × 63 MiB   = ~0.74 GiB
util 0.92 → 0.96       frees               = ~1.27 GiB
                                             ~2.01 GiB, enough for the head
```

Result: 2.29 GiB of KV → 178,895 tokens of pool, against a 131,072 per-request
ceiling, i.e. 1.36× concurrency at full length. VRAM settles at 29,353/32,624 MiB.

Three things to understand before touching these:

**Fewer slots do not make anything faster.** They free memory. This was measured
directly on the dense sibling: `official + MTP` at 16 slots and at 4 slots gave
17.5 and 17.2 tok/s — identical within noise. Slots are a memory lever, not a
speed lever.

**`util 0.96` is verified, not extrapolated.** It was tested with a real
87,533-token request; the server answered and `/health` stayed 200. That matters
because the ROCm allocator fragments more than CUDA's, so a value that survives
startup can still fail under a genuinely full context. Do not raise it further
without repeating that test.

**131072 is a ceiling, not a reservation.** vLLM manages KV as a shared paged
pool, so this is the maximum any single request may use. The model's native limit
is 262144; reaching it would require giving up the MTP head, which costs 4.5×.
Not a good trade for a single-user setup.

## Speculative decoding (MTP)

```dotenv
SPEC_CONFIG={"method":"qwen3_5_mtp","num_speculative_tokens":3}
```

15.7 → 70.6 tok/s single-stream. Draft acceptance 65–77%.

The `qwen3_5_mtp` method works on the `qwen3_5_moe` architecture — **verified on
this checkpoint, not inferred from the method name**. It was a real question: the
method is named for the dense 3.5 family, and the MoE MTP head contains experts.

It is a **latency** optimization, not a throughput one. Draft tokens compete for
compute with other requests, so past roughly 8 concurrent requests it turns
negative. On the dense sibling at 16 concurrent requests it measured 66.4 tok/s
aggregate against 70.0 without drafting, with TTFT p50 going from 7 to 19 s.

Hence the second supported configuration, for many users:

```dotenv
SPEC_CONFIG=
MAX_NUM_SEQS=16
GPU_MEM_UTIL=0.92
```

→ 149.3 tok/s aggregate at 16 concurrent requests. Same model, same image, one
line of difference, and roughly the opposite latency profile.

## Container image

```dotenv
VLLM_IMAGE=kyuz0/vllm-therock-gfx1201:rocm7.14.0-torch2.11.0-vllm0.27.1
```

A community build, and **not** a fallback. It contains
`RDNAHybridW4A16LinearKernel`, which does not exist upstream. Measured on the
dense 27B with everything else held constant: **36.7 vs 17.2 tok/s, i.e. 2.1×**
against the official AMD image, whose only option for this weight format is
`TritonW4A16LinearKernel` — not tuned for gfx12. The raw A/B is in
[`results/`](../results/) of the [dense repo](https://github.com/n3xtgentech/qwen38-27b-r9700).

Important nuance for this repo: **that kernel matters much less here.** It acts on
linear layers, and in a MoE most of the weights are experts, which go through the
generic `TritonWNA16Experts` backend. The MoE's advantage is architectural. The
practical consequence is that an RDNA-tuned MoE kernel would be pure upside — the
headroom has not been claimed yet.

The official image remains a valid fallback if a community update breaks:

```dotenv
VLLM_IMAGE=rocm/vllm:rocm7.14.0_rdna_ubuntu24.04_py3.14_pytorch_2.11.0_vllm_0.23.0
```

It uses less VRAM, so it tolerates more slots and longer context — at roughly half
the single-stream speed.

Do **not** use the "ROCm on Radeon and Ryzen" image: it targets gfx1150/gfx1151,
the Ryzen AI iGPUs, not the R9700.

## GPU selection is not optional

Two AMD GPUs are on the bus, both exposed as KFD nodes:

```
device HIP 0 -> gfx_target_version 120001  (simd 128)   R9700, 32 GB
device HIP 1 -> gfx_target_version 110500  (simd 32)    890M iGPU, shared memory
```

vLLM takes HIP device 0. Today that is the right one, but the ordering comes from
KFD enumeration — if it changed, the server would try to load 24 GB onto an iGPU
with shared system memory. `entrypoint.sh` therefore resolves the index by reading
`gfx_target_version` from each node's `properties` and matching `GPU_ARCH`, then
exports `HIP_VISIBLE_DEVICES`. Startup logs list every node and mark the choice.

Two details in that code that look like accidents and are not:

- Nodes with `simd_count 0` are CPU nodes. KFD lists them; HIP does not count
  them. Skipping them is what keeps the index arithmetic correct.
- The node list is sorted with `sort -V`, not lexicographically, so `node10` does
  not come before `node2`.

`tests/test_entrypoint.py` covers both against a faked topology, including the
case where the discrete card is absent (falls back to 0 with a warning) and where
no GPU node exists at all (hard failure — better than silently running on CPU and
looking like a slow GPU).

## ROCm levers

| Variable | Shipped | Why |
|---|---|---|
| `VLLM_USE_TRITON_FLASH_ATTN` | `1` | Triton is the beaten path on RDNA4; the CK/ASM variant targets CDNA |
| `VLLM_ROCM_USE_AITER` | `0` | AITER is tuned for MI300/MI350. Upstream does not enable it on gfx1201 and forcing it produces key errors |
| `TORCH_BLAS_PREFER_HIPBLASLT` | `1` | hipBLASLt has the good GEMM kernels for RDNA4 |
| `ATTENTION_BACKEND` | empty | let vLLM choose. `TRITON_ATTN` is the safe explicit value; `ROCM_AITER_UNIFIED_ATTN` exists for long-context issues on this card but AITER is immature on RDNA4 — only after the server works |
| `ENFORCE_EAGER` | `0` | disabling HIP graphs and torch.compile costs real throughput. It is the first thing to try if startup hangs in graph capture or JIT, which is the known RDNA4 freeze |
| `HIP_DEBUG` | `0` | serializes kernels so HIP errors become synchronous. Debug only, and slow — but without it a Python traceback points at the wrong operation |

## What is left on the table

- **An RDNA-tuned MoE kernel.** The experts currently use the generic Triton
  backend. This is the largest unclaimed win.
- **Text-only mode.** `--limit-mm-per-prompt '{"image":0,"video":0}'` frees the
  vision encoder cache. Untested here; worth it if you never send images.
- **Full 262144 context.** Requires giving up the MTP head, or a kernel that
  makes drafting cheaper in memory.
- **`--max-num-batched-tokens`.** Not swept on this model.
