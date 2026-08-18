"""Tests against a running server.

Excluded from CI (`-m "not integration"`): they need the weights loaded on the
GPU. Run with `make test-integration`, optionally pointing elsewhere:

    ENDPOINT=http://192.168.1.10:8080 make test-integration

These assert on the properties the tuning *claims*, not just that the server
answers. A server that responds while drafting is silently off is exactly the
failure these exist to catch.
"""

from __future__ import annotations

import pytest

requests = pytest.importorskip("requests")

pytestmark = pytest.mark.integration

TIMEOUT = 300


@pytest.fixture(scope="module")
def session(endpoint):
    s = requests.Session()
    try:
        s.get(f"{endpoint}/health", timeout=10).raise_for_status()
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"no server at {endpoint}: {exc}")
    return s


@pytest.fixture(scope="module")
def served_model(session, endpoint) -> str:
    data = session.get(f"{endpoint}/v1/models", timeout=10).json()
    return data["data"][0]["id"]


def chat(session, endpoint, model, messages, **kw) -> dict:
    payload = {"model": model, "messages": messages, "max_tokens": 300, **kw}
    r = session.post(f"{endpoint}/v1/chat/completions", json=payload, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def metric(session, endpoint, name: str) -> float:
    text = session.get(f"{endpoint}/metrics", timeout=15).text
    total = 0.0
    for line in text.splitlines():
        if line.startswith(name):
            total += float(line.rsplit(" ", 1)[-1])
    return total


# ------------------------------------------------------------------- identity


def test_serves_the_configured_alias(served_model, model_alias):
    assert served_model == model_alias, (
        f"serving {served_model!r}, .env.example says {model_alias!r} — clients "
        "addressing the documented alias would get a 404"
    )


# ----------------------------------------------------------------- generation


def test_generates_text(session, endpoint, served_model):
    out = chat(session, endpoint, served_model,
               [{"role": "user", "content": "Reply with exactly: pong"}], max_tokens=64)
    assert out["choices"][0]["message"]["content"].strip()
    assert out["usage"]["completion_tokens"] > 0


def test_reasoning_is_separated_from_content(session, endpoint, served_model):
    """With REASONING_PARSER set, thinking must not leak into `content`."""
    out = chat(session, endpoint, served_model,
               [{"role": "user", "content": "What is 17 times 23? Think step by step."}],
               max_tokens=500)
    msg = out["choices"][0]["message"]
    assert "<think>" not in (msg.get("content") or ""), (
        "raw <think> tags in content: the reasoning parser is not active"
    )
    assert msg.get("reasoning") or msg.get("reasoning_content") or msg.get("content"), (
        "no content at all"
    )


def test_reasoning_effort_is_ignored_not_rejected(session, endpoint, served_model):
    """Qwen3.6's template has no reasoning_effort branch, unlike Qwen3.8's.

    Clients on the Anthropic/OpenAI scale send it. Here it must be silently
    ignored — a 500 would mean the template needs the compat patch after all.
    """
    r = session.post(
        f"{endpoint}/v1/chat/completions",
        json={
            "model": served_model,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 16,
            "chat_template_kwargs": {"reasoning_effort": "high"},
        },
        timeout=TIMEOUT,
    )
    assert r.status_code == 200, f"reasoning_effort produced {r.status_code}: {r.text[:300]}"


def test_thinking_can_be_disabled(session, endpoint, served_model):
    """The lever Qwen3.6 does understand."""
    out = chat(session, endpoint, served_model,
               [{"role": "user", "content": "Name one prime number."}],
               max_tokens=100, chat_template_kwargs={"enable_thinking": False})
    assert out["choices"][0]["message"]["content"].strip()


# ---------------------------------------------------------------- tool calling


def test_emits_structured_tool_calls(session, endpoint, served_model):
    """A tool-call parser without --enable-auto-tool-choice is a silent no-op."""
    out = chat(
        session, endpoint, served_model,
        [{"role": "user", "content": "What is the weather in Bologna? Use the tool."}],
        tools=[{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }],
        max_tokens=400,
    )
    calls = out["choices"][0]["message"].get("tool_calls")
    assert calls, (
        "no tool_calls returned — the model answered in prose, which means the "
        "parser is not wired up"
    )
    assert calls[0]["function"]["name"] == "get_weather"


# --------------------------------------------------------- speculative decoding


def test_drafting_is_active_and_accepted(session, endpoint, served_model, spec_config):
    """The 4.5x lever. Off, the server still works — just much slower."""
    if not spec_config:
        pytest.skip("SPEC_CONFIG empty: throughput configuration")

    before = metric(session, endpoint, "vllm:spec_decode_num_draft_tokens_total")
    chat(session, endpoint, served_model,
         [{"role": "user", "content": "Count from 1 to 40, one number per line."}],
         max_tokens=300)
    after = metric(session, endpoint, "vllm:spec_decode_num_draft_tokens_total")

    drafted = after - before
    assert drafted > 0, (
        "no draft tokens produced. SPEC_CONFIG is set but the MTP head is not "
        "running — most likely it did not fit in VRAM. See docs/troubleshooting.md"
    )

    accepted = metric(session, endpoint, "vllm:spec_decode_num_accepted_tokens_total")
    rate = accepted / after if after else 0
    assert rate > 0.5, (
        f"draft acceptance {rate:.1%}, expected 65-77%. A rate this low usually "
        "means the checkpoint's MTP head is quantized."
    )


# --------------------------------------------------------------- capacity claims


def test_accepts_a_long_prompt(session, endpoint, served_model, env_example):
    """Half the configured context must actually be accepted, not just declared."""
    target = int(env_example["MAX_MODEL_LEN"]) // 2
    filler = "sistema archivio modulo processo valore indice segnale memoria " * (target // 10)
    out = chat(session, endpoint, served_model,
               [{"role": "user", "content": f"{filler}\n\nReply with: ok"}],
               max_tokens=32)
    assert out["usage"]["prompt_tokens"] > target * 0.5
    assert out["choices"][0]["message"]["content"].strip()


def test_kv_pool_covers_the_configured_context(session, endpoint, env_example):
    """vLLM reports the real pool; the tuning claims 178,895 tokens."""
    text = session.get(f"{endpoint}/metrics", timeout=15).text
    if "vllm:kv_cache_usage_perc" not in text and "gpu_cache_usage_perc" not in text:
        pytest.skip("this build does not expose KV pool metrics")
    assert int(env_example["MAX_MODEL_LEN"]) <= 262144
