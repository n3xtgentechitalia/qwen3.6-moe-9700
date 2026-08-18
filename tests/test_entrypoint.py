"""What entrypoint.sh actually hands to `vllm serve`.

The entrypoint is the only place where configuration becomes a command line, so
a silent mistake here is a silent misconfiguration in production — the server
still starts, it just serves something other than what .env says. These tests run
it for real against a stubbed `vllm` and inspect the argv.
"""

from __future__ import annotations

import pytest

from _harness import GFX1150, GFX1201


# ------------------------------------------------------------ the basic shape


def test_serve_is_the_first_argument(run_entrypoint):
    r = run_entrypoint()
    assert r.rc == 0, r.stdout
    assert r.argv[0] == "serve"


def test_model_path_is_positional(run_entrypoint, tmp_path):
    r = run_entrypoint()
    assert r.argv[1].endswith("fake-checkpoint")
    assert "--model" not in r.argv, "vLLM takes the model as a positional argument"


def test_alias_is_what_clients_request(run_entrypoint):
    r = run_entrypoint(ALIAS="qwen3.6-35b-a3b")
    assert r.value_of("--served-model-name") == "qwen3.6-35b-a3b"


def test_binds_inside_the_container_not_the_host_port(run_entrypoint):
    """8000 in-container; the host mapping is docker-compose's job."""
    r = run_entrypoint(HOST_PORT="9999")
    assert r.value_of("--port") == "8000"
    assert r.value_of("--host") == "0.0.0.0"


def test_missing_model_directory_fails_loudly(run_entrypoint):
    r = run_entrypoint(model_exists=False)
    assert r.rc != 0
    assert "modello non trovato" in r.stdout
    assert r.argv == [], "vllm must not be executed when the weights are absent"


# -------------------------------------------------------- the three tuned knobs


def test_tuned_values_reach_the_command_line(run_entrypoint):
    r = run_entrypoint(MAX_MODEL_LEN="131072", MAX_NUM_SEQS="4", GPU_MEM_UTIL="0.96")
    assert r.value_of("--max-model-len") == "131072"
    assert r.value_of("--max-num-seqs") == "4"
    assert r.value_of("--gpu-memory-utilization") == "0.96"


def test_fallbacks_exist_but_differ_from_the_tuned_values(run_entrypoint, env_example):
    """A missing .env must not look like a working configuration.

    The hardcoded fallbacks are deliberately generic (16 slots, util 0.90). This
    test documents that they are NOT the tuned ones, which is why
    test_env_contract insists every key is present in .env.example.
    """
    r = run_entrypoint(MAX_NUM_SEQS="", GPU_MEM_UTIL="")
    assert r.value_of("--max-num-seqs") == "16"
    assert r.value_of("--gpu-memory-utilization") == "0.90"
    assert env_example["MAX_NUM_SEQS"] != "16"


# ----------------------------------------------------------------- KV cache


def test_kv_cache_dtype_passed_when_set(run_entrypoint):
    r = run_entrypoint(KV_CACHE_DTYPE="fp8")
    assert r.value_of("--kv-cache-dtype") == "fp8"


def test_kv_cache_flag_omitted_when_empty(run_entrypoint):
    r = run_entrypoint(KV_CACHE_DTYPE="")
    assert "--kv-cache-dtype" not in r.argv
    assert "default del modello" in r.stdout, "the operator should be told it doubled"


# --------------------------------------------------- speculative decoding (MTP)


def test_spec_config_passed_verbatim(run_entrypoint, env_example):
    spec = env_example["SPEC_CONFIG"]
    r = run_entrypoint(SPEC_CONFIG=spec)
    assert r.value_of("--speculative-config") == spec


def test_spec_config_survives_json_quoting(run_entrypoint):
    """The value contains braces and quotes; word splitting would mangle it."""
    r = run_entrypoint(SPEC_CONFIG='{"method":"qwen3_5_mtp","num_speculative_tokens":3}')
    assert r.count("--speculative-config") == 1
    assert r.value_of("--speculative-config").endswith("}")


def test_empty_spec_config_disables_drafting(run_entrypoint):
    r = run_entrypoint(SPEC_CONFIG="")
    assert "--speculative-config" not in r.argv
    assert "disattivato" in r.stdout


# ------------------------------------------------------------- chat template


def test_chat_template_omitted_when_unset(run_entrypoint):
    """Qwen3.6 needs no compat patch — its template has no reasoning_effort branch."""
    r = run_entrypoint(CHAT_TEMPLATE="")
    assert "--chat-template" not in r.argv


def test_missing_template_file_warns_and_falls_back(run_entrypoint):
    r = run_entrypoint(CHAT_TEMPLATE="/does/not/exist.jinja")
    assert r.rc == 0, "a missing template must not stop the server"
    assert "--chat-template" not in r.argv
    assert "non trovato" in r.stdout


def test_existing_template_file_is_used(run_entrypoint, tmp_path):
    tpl = tmp_path / "tpl.jinja"
    tpl.write_text("{{ messages }}")
    r = run_entrypoint(CHAT_TEMPLATE=str(tpl))
    assert r.value_of("--chat-template") == str(tpl)


# ------------------------------------------------------- parsers and tool calls


def test_tool_calling_requires_auto_choice(run_entrypoint):
    """--tool-call-parser without --enable-auto-tool-choice is a silent no-op."""
    r = run_entrypoint(TOOL_CALL_PARSER="qwen3_xml")
    assert "--enable-auto-tool-choice" in r.argv
    assert r.value_of("--tool-call-parser") == "qwen3_xml"


def test_no_tool_flags_when_parser_unset(run_entrypoint):
    r = run_entrypoint(TOOL_CALL_PARSER="")
    assert "--enable-auto-tool-choice" not in r.argv
    assert "--tool-call-parser" not in r.argv


def test_reasoning_parser_passed(run_entrypoint):
    r = run_entrypoint(REASONING_PARSER="qwen3")
    assert r.value_of("--reasoning-parser") == "qwen3"


# ---------------------------------------------------------------- ROCm levers


def test_enforce_eager_only_when_requested(run_entrypoint):
    assert "--enforce-eager" not in run_entrypoint(ENFORCE_EAGER="0").argv
    r = run_entrypoint(ENFORCE_EAGER="1")
    assert "--enforce-eager" in r.argv
    assert "Piu' lento" in r.stdout or "piu' lento" in r.stdout.lower()


def test_attention_backend_optional(run_entrypoint):
    assert "--attention-backend" not in run_entrypoint(ATTENTION_BACKEND="").argv
    r = run_entrypoint(ATTENTION_BACKEND="TRITON_ATTN")
    assert r.value_of("--attention-backend") == "TRITON_ATTN"


def test_hip_debug_warns_about_the_cost(run_entrypoint):
    r = run_entrypoint(HIP_DEBUG="1")
    assert "molto piu' lento" in r.stdout.lower() or "Solo per debug" in r.stdout


def test_extra_args_are_word_split(run_entrypoint):
    r = run_entrypoint(EXTRA_ARGS="--max-num-batched-tokens 4096")
    assert r.value_of("--max-num-batched-tokens") == "4096"


# ------------------------------------------------------------------- security


def test_api_key_passed_when_set(run_entrypoint):
    r = run_entrypoint(API_KEY="s3cret-token")
    assert r.value_of("--api-key") == "s3cret-token"


def test_empty_api_key_produces_an_explicit_warning(run_entrypoint):
    """The open-endpoint warning is the only signal the operator gets."""
    r = run_entrypoint(API_KEY="")
    assert "--api-key" not in r.argv
    assert "nessuna API key" in r.stdout


# --------------------------------------------------------------- GPU selection
#
# This is the part that stops 24 GB of weights being sent to the 890M iGPU.


def test_picks_the_discrete_card_regardless_of_enumeration_order(run_entrypoint):
    r = run_entrypoint(kfd=[GFX1150, GFX1201], GPU_ARCH="gfx1201")
    assert r.rc == 0, r.stdout
    assert "HIP dev:   1" in r.stdout, "should have skipped the iGPU at index 0"


def test_picks_index_zero_when_the_discrete_card_is_first(run_entrypoint):
    r = run_entrypoint(kfd=[GFX1201, GFX1150], GPU_ARCH="gfx1201")
    assert "HIP dev:   0" in r.stdout


def test_cpu_nodes_do_not_shift_the_index(run_entrypoint):
    """KFD lists CPU nodes too (simd_count 0); HIP does not count them."""
    r = run_entrypoint(kfd=[GFX1201], GPU_ARCH="gfx1201")
    assert "HIP dev:   0" in r.stdout


def test_numeric_gpu_arch_forces_the_index(run_entrypoint):
    r = run_entrypoint(kfd=[GFX1150, GFX1201], GPU_ARCH="1")
    assert "indice 1 forzato" in r.stdout
    assert "HIP dev:   1" in r.stdout


def test_falls_back_to_zero_with_a_warning_when_arch_absent(run_entrypoint):
    r = run_entrypoint(kfd=[GFX1150], GPU_ARCH="gfx1201")
    assert r.rc == 0
    assert "non trovato" in r.stdout
    assert "HIP dev:   0" in r.stdout


def test_no_gpu_nodes_is_a_hard_failure(run_entrypoint, tmp_path):
    """Better to fail than to fall back to CPU and look like a slow GPU."""
    empty = tmp_path / "empty-kfd" / "nodes"
    empty.mkdir(parents=True)
    r = run_entrypoint(KFD_NODES=str(empty), GPU_ARCH="gfx1201")
    assert r.rc != 0
    assert "nessun nodo GPU" in r.stdout
    assert r.argv == []


def test_unparseable_gpu_arch_degrades_gracefully(run_entrypoint):
    r = run_entrypoint(kfd=[GFX1201], GPU_ARCH="rtx5090")
    assert r.rc == 0
    assert "non interpretabile" in r.stdout
    assert "HIP dev:   0" in r.stdout


# ------------------------------------------------------------------ operability


def test_final_command_is_echoed_before_exec(run_entrypoint):
    """Startup logs must show the exact command, for post-mortems."""
    r = run_entrypoint()
    assert "comando finale:" in r.stdout
    assert "vllm serve" in r.stdout


@pytest.mark.parametrize("flag", ["--max-model-len", "--max-num-seqs", "--gpu-memory-utilization"])
def test_no_duplicate_flags(run_entrypoint, flag):
    """A duplicated flag means vLLM silently uses the last one."""
    assert run_entrypoint().count(flag) == 1
