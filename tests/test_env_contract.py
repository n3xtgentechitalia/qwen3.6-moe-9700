"""The .env contract.

Two failure modes these tests exist for:

1. A key the entrypoint reads is missing from .env.example, so a fresh clone
   silently runs on a hardcoded default instead of the documented value. That is
   how you end up serving 16 slots when the tuning assumed 4.
2. A key sits in .env.example that nothing reads any more — dead configuration
   that later readers will trust and tune.

The VRAM budget assertions encode the arithmetic from docs/tuning.md. They are
not style checks: on a 32 GB card each of these three values converts directly
into whether the MTP head loads at all.
"""

from __future__ import annotations

import json
import re

import pytest

from _harness import parse_dotenv

# Keys the entrypoint reads with a hardcoded fallback. They must all be present
# in .env.example so the documented value wins over the fallback.
REQUIRED = [
    "VLLM_IMAGE",
    "BIND_ADDR",
    "HOST_PORT",
    "API_KEY",
    "GPU_ARCH",
    "VIDEO_GID",
    "RENDER_GID",
    "MODEL",
    "ALIAS",
    "MAX_MODEL_LEN",
    "MAX_NUM_SEQS",
    "GPU_MEM_UTIL",
    "KV_CACHE_DTYPE",
    "SPEC_CONFIG",
    "CHAT_TEMPLATE",
    "REASONING_PARSER",
    "TOOL_CALL_PARSER",
    "ATTENTION_BACKEND",
    "VLLM_USE_TRITON_FLASH_ATTN",
    "VLLM_ROCM_USE_AITER",
    "TORCH_BLAS_PREFER_HIPBLASLT",
    "ENFORCE_EAGER",
    "HIP_DEBUG",
    "EXTRA_ARGS",
]


def test_all_required_keys_present(env_example):
    missing = [k for k in REQUIRED if k not in env_example]
    assert not missing, f"missing from .env.example: {missing}"


def test_no_undocumented_keys(env_example):
    extra = sorted(set(env_example) - set(REQUIRED))
    assert not extra, (
        f"keys in .env.example that nothing reads: {extra}. Either wire them up "
        "in entrypoint.sh / docker-compose.yml or delete them."
    )


def test_every_key_is_actually_consumed(repo, env_example):
    """Cross-check against the two files that read configuration."""
    sources = (repo / "entrypoint.sh").read_text() + (repo / "docker-compose.yml").read_text()
    unused = [k for k in env_example if k not in sources]
    assert not unused, f"declared but never referenced: {unused}"


# --------------------------------------------------------------------- secrets


def test_api_key_is_empty_in_the_example(env_example):
    """A committed API key is a leaked credential, even a placeholder one."""
    assert env_example["API_KEY"] == "", (
        "API_KEY must ship empty. Real keys belong in .env, which is gitignored."
    )


def test_no_secret_shaped_values(env_example):
    suspicious = {
        k: v
        for k, v in env_example.items()
        if re.fullmatch(r"[A-Za-z0-9+/=_-]{24,}", v) and k not in {"VLLM_IMAGE", "MODEL"}
    }
    assert not suspicious, f"these look like credentials: {list(suspicious)}"


# ------------------------------------------------------------- VRAM arithmetic


def test_gpu_mem_util_is_a_fraction(env_example):
    util = float(env_example["GPU_MEM_UTIL"])
    assert 0.0 < util <= 1.0, "GPU_MEM_UTIL is a fraction of total VRAM, not a percentage"


def test_gpu_mem_util_matches_the_documented_tuning(env_example):
    """0.96 is the verified value; below it the 2.81 GiB MTP head stops fitting."""
    assert float(env_example["GPU_MEM_UTIL"]) == pytest.approx(0.96), (
        "docs/tuning.md derives 0.96 from a measured VRAM budget. Changing it "
        "requires redoing that arithmetic and updating the doc in the same commit."
    )


def test_slots_and_mtp_are_consistent(env_example):
    """With the MTP head on, 16 slots leave 0.03 GiB of KV — measured."""
    slots = int(env_example["MAX_NUM_SEQS"])
    mtp_on = bool(env_example["SPEC_CONFIG"].strip())
    assert slots >= 1
    if mtp_on:
        assert slots <= 4, (
            f"MAX_NUM_SEQS={slots} with speculative decoding enabled does not fit "
            "in 32 GB. Either drop to 4 or clear SPEC_CONFIG for the throughput "
            "configuration (see .env.example)."
        )


def test_context_within_the_model_native_limit(env_example):
    ctx = int(env_example["MAX_MODEL_LEN"])
    assert 0 < ctx <= 262144, "Qwen3.6-35B-A3B is a 262144-token model"


def test_kv_cache_dtype_is_native_on_rdna4(env_example):
    assert env_example["KV_CACHE_DTYPE"] in {"", "fp8", "fp8_e4m3"}, (
        "RDNA4 has native fp8 e4m3. fp8_e5m2 or an exotic dtype would fall back "
        "to a slow path, and bf16 doubles KV cost per token."
    )


# -------------------------------------------------------------- MTP / spec cfg


def test_spec_config_is_valid_json(env_example):
    raw = env_example["SPEC_CONFIG"]
    if not raw:
        pytest.skip("speculative decoding disabled")
    cfg = json.loads(raw)  # vLLM parses this with json.loads too
    assert cfg["method"] == "qwen3_5_mtp", (
        "the MTP head in this checkpoint is a qwen3_5_mtp head; other methods "
        "would need a separate draft model"
    )
    assert 1 <= cfg["num_speculative_tokens"] <= 8


def test_spec_config_has_no_spaces(env_example):
    """docker compose does not quote env_file values: a space truncates it."""
    assert " " not in env_example["SPEC_CONFIG"], (
        "SPEC_CONFIG must be compact JSON — a space would make vLLM receive a "
        "truncated argument"
    )


# --------------------------------------------------------- ROCm-specific levers


def test_aiter_is_off(env_example):
    assert env_example["VLLM_ROCM_USE_AITER"] == "0", (
        "AITER targets CDNA (MI300/MI350). On gfx1201 forcing it produces key errors."
    )


def test_debug_levers_are_off_by_default(env_example):
    assert env_example["HIP_DEBUG"] == "0", "HIP_DEBUG serializes kernels: debug only"
    assert env_example["ENFORCE_EAGER"] == "0", (
        "ENFORCE_EAGER disables HIP graphs; it is a workaround, not a default"
    )


def test_gpu_arch_targets_the_discrete_card(env_example):
    """gfx1150 is the iGPU. Selecting it would try to load 24 GB into shared memory."""
    arch = env_example["GPU_ARCH"]
    assert arch == "gfx1201" or arch.isdigit(), (
        f"GPU_ARCH={arch!r}: expected gfx1201 (the R9700) or a numeric HIP index"
    )
    assert arch != "gfx1150", "that is the 890M iGPU"


# --------------------------------------------------------------- documentation


def test_readmes_stay_in_sync(repo):
    """Both READMEs must exist and cover the same headings count-wise."""
    en = (repo / "README.md").read_text()
    it = (repo / "README.it.md").read_text()
    n_en = len(re.findall(r"^## ", en, re.M))
    n_it = len(re.findall(r"^## ", it, re.M))
    assert n_en == n_it, (
        f"README.md has {n_en} sections, README.it.md has {n_it}: they have drifted"
    )


def test_documented_defaults_match_the_example(repo, env_example):
    """Headline numbers in the README must be the ones actually shipped."""
    readme = (repo / "README.md").read_text()
    for key in ("MAX_MODEL_LEN", "MAX_NUM_SEQS", "GPU_MEM_UTIL"):
        assert f"{key}={env_example[key]}" in readme, (
            f"README.md does not show {key}={env_example[key]}; either the doc or "
            "the example is stale"
        )


def test_example_env_is_parseable_by_compose_rules(repo):
    """Reparsing catches a stray `export` or a multi-line value."""
    parsed = parse_dotenv(repo / ".env.example")
    assert parsed, ".env.example produced no keys"
    assert not any(k.startswith("export") for k in parsed)
