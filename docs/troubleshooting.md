# Troubleshooting

Start with `make logs`. The entrypoint prints the full `vllm serve` command it
assembled before exec'ing it, so the first thing to check is whether the flags
match your `.env` — a surprising number of "it is slow" reports are a `.env` that
was never copied from `.env.example`.

Ordered by how often each actually happens on this hardware.

## It starts, but everything is ~4.5× slower than documented

The MTP head did not load. Nothing fails, so nothing in the logs shouts about it.

```bash
make logs | grep -iE 'speculative|mtp|draft'
curl -s localhost:8080/metrics | grep spec_decode
```

If the counters are absent or zero, drafting is off. Causes, in order:

1. **`SPEC_CONFIG` is empty in your `.env`.** Check it is one line of compact
   JSON with no spaces — a space truncates the value, because docker compose does
   not quote `env_file` values.
2. **Not enough VRAM for the head.** It needs 2.81 GiB. With `MAX_NUM_SEQS=16` at
   `GPU_MEM_UTIL=0.92` there is 0.03 GiB of KV left and the head silently does not
   fit. Use 4 slots and 0.96 — see [tuning.md](tuning.md#why-4-slots-131072-context-and-util-096).
3. **The checkpoint's MTP head is quantized.** Re-run `./scripts/download-model.sh`
   and read its "Controlli" section. A 4-bit draft head produces near-zero
   acceptance. Use `Avesed/Qwen3.6-35B-A3B-INT4-W4A16`.

## `No available memory for the cache blocks`

The classic. Weights plus overhead left no room for KV. In order of preference:

```dotenv
MAX_NUM_SEQS=4        # each slot costs ~63 MiB of DeltaNet state
GPU_MEM_UTIL=0.96     # each 4 points is worth ~1.3 GiB
MAX_MODEL_LEN=98304   # each token costs ~10 KiB of fp8 KV
```

Raise `GPU_MEM_UTIL` before cutting context. Above 0.96 you are in territory that
needs verifying with a genuinely full request, not just a successful start-up —
the ROCm allocator fragments more than CUDA's.

## `max_num_seqs exceeds available Mamba cache blocks`

Every decoding sequence needs one DeltaNet state block. Lower `MAX_NUM_SEQS` to
the number vLLM prints in the message.

## Startup hangs in "Capturing CUDA graphs" or in JIT compilation

The known RDNA4 freeze.

```dotenv
ENFORCE_EAGER=1
```

Costs throughput but unblocks, so you can investigate with a working server. It
did **not** reproduce on the reference machine with this image — graph capture and
`torch.compile` both completed — so if it happens to you, the image or driver
version is the variable.

## The wrong GPU was selected

Symptom: an out-of-memory allocating weights with a number far below 32 GB, or
absurd slowness. The 890M iGPU has shared system memory and looks like a valid
device.

```bash
make logs | grep -A5 'cerco gfx'
```

The startup log lists every KFD node with its `gfx_target_version` and marks the
one chosen. `120001` is the R9700, `110500` the iGPU. If the choice is wrong, force
the index:

```dotenv
GPU_ARCH=0      # a plain integer is used as HIP_VISIBLE_DEVICES directly
```

## `nessun nodo GPU in /sys/class/kfd`

`/dev/kfd` did not reach the container, or the card is not on the bus.

```bash
ls -l /dev/kfd /dev/dri                # on the host
getent group render video              # GIDs for .env — yours will differ
lspci -k | grep -iA2 'VGA\|Display'
```

Fix `VIDEO_GID` and `RENDER_GID` in `.env` to match your host. On the reference
machine they are 44 and 990; there is no reason yours would be the same.

**If `lspci` does not see the card at all** and it is attached over OCuLink: this
happens. The card can drop off the PCI bus, and a warm rescan of the hotplug slots
sometimes recovers it without a reboot. The sibling repo
[`muse-glimmer-5090`](https://github.com/n3xtgentech/muse-glimmer-5090) ships
`scripts/restart-with-gpu-recovery.sh`, which automates the diagnosis and the
rescan attempt.

## `fp8` KV cache rejected

Clear it **and** cut the context, because bf16 KV costs twice as much per token:

```dotenv
KV_CACHE_DTYPE=
MAX_MODEL_LEN=65536
```

## Claude Code (or another client) gets HTTP 500

On **Qwen3.8** this was `reasoning_effort`: the chat template raised on values
outside its own scale, and clients using the Anthropic/OpenAI scale send `high`.
That is what `chat_template_compat.jinja` patches in the 3.8 repos.

**On Qwen3.6 this cannot be the cause** — its template has no `reasoning_effort`
branch at all, so the parameter is ignored silently. If you get a 500 here, read
the traceback; it is something else.

What Qwen3.6 does understand:

```jsonc
"chat_template_kwargs": {"enable_thinking": false}
```

## Tool calls come back as plain text

`TOOL_CALL_PARSER` must be set, and the entrypoint then adds
`--enable-auto-tool-choice` alongside it — one without the other is a silent
no-op. `make test` asserts this pairing.

```dotenv
TOOL_CALL_PARSER=qwen3_xml
```

If you switched away from a Qwen model, both parsers and possibly the template are
wrong: they are family-specific.

## A Python traceback points at an operation that makes no sense

HIP reports errors asynchronously, so the traceback blames whatever ran next.

```dotenv
HIP_DEBUG=1
```

Serializes kernels and makes errors synchronous. Very slow. Turn it off afterwards.

## First start seems to hang for minutes

Expected: ~3.5 minutes. 24 GB over a PCIe x4 link, plus Triton compiling the
DeltaNet and MoE kernels at runtime. `start_period` in the healthcheck is 1800 s
for this reason — do not lower it, or Docker will kill a container that is working
correctly.

Watch progress rather than guessing:

```bash
make logs
```

Later starts reuse `cache/`. If every start recompiles, check that the
`cache/triton` volume is mounted and writable.

## `make lint` fails on a clean clone

It needs `shellcheck` and `yamllint`, which are not runtime dependencies:

```bash
sudo apt install shellcheck && pip install yamllint
```

CI installs both. `make test` needs only `pip install -r tests/requirements.txt`,
and `python3 tests/_harness.py` needs nothing at all.

## Getting help

Open an issue with the output of `make lint test`, your `.env` (redact `API_KEY`),
and the first 50 lines of `make logs`. The issue template asks for exactly this.
