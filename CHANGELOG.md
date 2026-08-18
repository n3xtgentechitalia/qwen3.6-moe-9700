# Changelog

All notable changes to this configuration. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); this project versions
the *configuration*, so a release is a set of tuning values proven together on the
reference hardware.

## [Unreleased]

### Added
- Bilingual documentation, MIT license, CI, and a unit test suite that needs
  neither a GPU nor the model weights.
- `KFD_NODES` override in `entrypoint.sh`, so GPU selection can be tested against
  a faked KFD topology. Production behaviour is unchanged when it is unset.

### Changed
- KFD node ordering now uses `sort -V` on the full path instead of
  `sort -t/ -k7 -V`. Same result on `/sys` paths, but no longer dependent on the
  directory being exactly seven path components deep.

### Fixed
- `scripts/download-model.sh` defaulted to `cyankiwi/Qwen3.8-27B-AWQ-INT4` — the
  dense 27B checkpoint, not this model. A fresh clone would have downloaded 21 GB
  of the wrong weights.
- `scripts/compare-configs.sh` referenced the `qwen38-amd` container throughout,
  so health checks and log greps watched the wrong container, and warm-up
  requests used the `qwen3.8-27b` alias.
- `entrypoint.sh` fell back to `ALIAS=qwen3.8-27b` when unset.
- `docker-compose.yml` mounted `./chat_template_compat.jinja`, which does not
  exist for this model — Docker silently created a *directory* at that path.
  Qwen3.6 needs no template patch, so the mount is gone.
- `scripts/bench.py` docstring described the NVFP4 setup.

## [1.0.0] — 2026-08-18

First configuration that fits the MTP head and full context together in 32 GB.

### Added
- vLLM on ROCm serving `Avesed/Qwen3.6-35B-A3B-INT4-W4A16`, chosen from five
  4-bit variants by counting quantized MTP tensors in the weight index rather
  than trusting `quantization_config.ignore`.
- Speculative decoding via the in-checkpoint MTP head:
  **15.7 → 70.6 tok/s single-stream (4.5×)**, draft acceptance 65–77%.
  `method: qwen3_5_mtp` verified against the `qwen3_5_moe` architecture.
- GPU selection by `gfx_target_version`, so the 890M iGPU is never picked.
- Persisted vLLM / Triton / MIOpen caches — the DeltaNet and MoE Triton kernels
  compile at runtime and cost minutes per start otherwise.
- `scripts/compare-configs.sh`, which restores `.env` on exit and distinguishes a
  slow start from a crash-loop.

### Tuning decisions
- `MAX_NUM_SEQS=4`, `GPU_MEM_UTIL=0.96`, `MAX_MODEL_LEN=131072`. Measured: 16
  slots at util 0.92 leaves 0.03 GiB of KV and the MTP head does not load.
  Dropping to 4 slots frees ~0.74 GiB of DeltaNet state, util 0.96 adds ~1.27 GiB,
  and together they fit the head plus 131072 tokens. Verified with a real
  87,533-token request; VRAM 29,353/32,624 MiB.
- Community image `kyuz0/vllm-therock-gfx1201` over the official AMD one. Worth
  2.1× on the dense sibling; less here, since MoE experts use the generic Triton
  backend rather than the RDNA-tuned linear kernel.
- `CHAT_TEMPLATE` empty: Qwen3.6's template has no `reasoning_effort` branch, so
  the compat patch needed for Qwen3.8 is unnecessary and inapplicable.

### Known limitations
- Native context is 262144; 131072 is the most that coexists with the MTP head.
- MTP is a latency win only. Past ~8 concurrent requests it turns negative; the
  throughput configuration is documented in `.env.example`.
- MoE experts have no RDNA-tuned kernel yet. Unclaimed headroom.
