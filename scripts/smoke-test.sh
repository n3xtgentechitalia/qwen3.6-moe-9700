#!/usr/bin/env bash
#
# Functional check of a running endpoint. Answers "is this thing actually
# serving what the tuning assumes", not "is the port open".
#
# Every check maps to a way this setup has silently misbehaved:
#   - drafting off, so 4.5x slower with no error anywhere
#   - tool calls returned as plain text (parser not paired with auto-choice)
#   - reasoning text leaking into `content` instead of the reasoning field
#
#   ./scripts/smoke-test.sh [http://host:port]
set -uo pipefail

BASE="${1:-http://localhost:8080}"
ALIAS="${ALIAS:-qwen3.6-35b-a3b}"
KEY="${API_KEY:-}"
AUTH=()
[ -n "$KEY" ] && AUTH=(-H "Authorization: Bearer ${KEY}")
JSON=(-H "Content-Type: application/json")

pass=0; fail=0; warn=0
say()  { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
ok()   { printf '  \033[1;32mOK\033[0m    %s\n' "$*"; pass=$((pass+1)); }
bad()  { printf '  \033[1;31mFAIL\033[0m  %s\n' "$*"; fail=$((fail+1)); }
note() { printf '  \033[1;33mWARN\033[0m  %s\n' "$*"; warn=$((warn+1)); }

need() { command -v "$1" >/dev/null 2>&1 || { echo "serve $1"; exit 2; }; }
need curl
need jq

# ----------------------------------------------------------------- 1. liveness
say "1/6  Health"
if curl -fsS --max-time 10 "${AUTH[@]}" "$BASE/health" >/dev/null; then
    ok "server raggiungibile su $BASE"
else
    bad "nessuna risposta da $BASE/health"
    echo "     Il primo avvio richiede ~3,5 min: make logs"
    exit 1
fi

# ------------------------------------------------------------------ 2. identity
say "2/6  Modello servito"
served="$(curl -fsS "${AUTH[@]}" "$BASE/v1/models" | jq -r '.data[0].id // empty')"
if [ "$served" = "$ALIAS" ]; then
    ok "alias '$served' come atteso"
elif [ -n "$served" ]; then
    note "serve '$served', atteso '$ALIAS' — i client che usano l'alias falliranno"
else
    bad "/v1/models non ha restituito un modello"
fi

# ------------------------------------------------------------- 3. generation
say "3/6  Generazione"
resp="$(curl -fsS "${AUTH[@]}" "${JSON[@]}" "$BASE/v1/chat/completions" -d "{
  \"model\": \"$served\",
  \"messages\": [{\"role\": \"user\", \"content\": \"Scrivi una funzione Python che inverte una lista senza usare reversed() o slicing negativo.\"}],
  \"max_tokens\": 400, \"temperature\": 1.0
}" 2>&1)"

if content="$(jq -er '.choices[0].message.content' <<<"$resp" 2>/dev/null)"; then
    [ -n "$content" ] && ok "risposta non vuota ($(jq -r '.usage.completion_tokens' <<<"$resp") token)" \
                      || bad "content vuoto"
    grep -q 'def ' <<<"$content" && ok "contiene codice Python" \
                                 || note "nessun 'def ' nella risposta"
else
    bad "richiesta rifiutata"
    head -c 400 <<<"$resp"; echo
fi

# --------------------------------------------------------------- 4. reasoning
say "4/6  Reasoning separato dal contenuto"
# Qwen3.6 usa enable_thinking, NON reasoning_effort (arrivato col 3.8).
rr="$(curl -fsS "${AUTH[@]}" "${JSON[@]}" "$BASE/v1/chat/completions" -d "{
  \"model\": \"$served\",
  \"messages\": [{\"role\": \"user\", \"content\": \"Quanto fa 17 per 23? Ragiona passo a passo.\"}],
  \"max_tokens\": 500
}" 2>&1)"
if jq -e '.choices[0].message | has("reasoning") or has("reasoning_content")' <<<"$rr" >/dev/null 2>&1; then
    ok "il reasoning arriva in un campo dedicato (parser qwen3 attivo)"
else
    note "nessun campo reasoning: REASONING_PARSER non e' attivo, il pensiero"
    note "finisce dentro content e i client lo mostreranno all'utente"
fi
jq -r '.choices[0].message.content // ""' <<<"$rr" | grep -q '<think>' \
    && bad "tag <think> grezzi in content: il parser non sta separando" \
    || ok "nessun tag grezzo in content"

# Verifica che il modello NON fallisca su reasoning_effort (deve ignorarlo).
re="$(curl -s -o /dev/null -w '%{http_code}' "${AUTH[@]}" "${JSON[@]}" \
     "$BASE/v1/chat/completions" -d "{
  \"model\": \"$served\", \"max_tokens\": 20,
  \"messages\": [{\"role\": \"user\", \"content\": \"ciao\"}],
  \"chat_template_kwargs\": {\"reasoning_effort\": \"high\"}
}")"
[ "$re" = "200" ] && ok "reasoning_effort ignorato senza errore (atteso su Qwen3.6)" \
                  || bad "reasoning_effort ha prodotto HTTP $re: serve una patch del template"

# ------------------------------------------------------------- 5. tool calling
say "5/6  Tool calling"
tc="$(curl -fsS "${AUTH[@]}" "${JSON[@]}" "$BASE/v1/chat/completions" -d "{
  \"model\": \"$served\",
  \"messages\": [{\"role\": \"user\", \"content\": \"Che tempo fa a Bologna? Usa lo strumento.\"}],
  \"tools\": [{\"type\": \"function\", \"function\": {
     \"name\": \"get_weather\",
     \"description\": \"Meteo attuale di una citta\",
     \"parameters\": {\"type\": \"object\",
        \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}],
  \"max_tokens\": 400
}" 2>&1)"
if jq -e '.choices[0].message.tool_calls[0].function.name' <<<"$tc" >/dev/null 2>&1; then
    ok "tool call strutturata: $(jq -r '.choices[0].message.tool_calls[0].function.name' <<<"$tc")"
    jq -e '.choices[0].message.tool_calls[0].function.arguments | fromjson.city' <<<"$tc" >/dev/null 2>&1 \
        && ok "argomenti JSON validi" || note "argomenti non parsabili come JSON"
else
    bad "nessuna tool_calls: TOOL_CALL_PARSER non attivo, o manca --enable-auto-tool-choice"
    jq -r '.choices[0].message.content // .' <<<"$tc" | head -c 300; echo
fi

# ------------------------------------------------------ 6. speculative decoding
say "6/6  Speculative decoding (MTP)"
m="$(curl -fsS "${AUTH[@]}" "$BASE/metrics" 2>/dev/null || true)"
d_n="$(grep -E '^vllm:spec_decode_num_draft_tokens_total' <<<"$m" | awk '{print $NF}' | head -1)"
d_a="$(grep -E '^vllm:spec_decode_num_accepted_tokens_total' <<<"$m" | awk '{print $NF}' | head -1)"
if [ -n "${d_n:-}" ] && [ "${d_n%.*}" -gt 0 ] 2>/dev/null; then
    rate="$(awk -v a="${d_a:-0}" -v n="$d_n" 'BEGIN{printf "%.1f", (n>0? a/n*100 : 0)}')"
    ok "MTP attivo: ${d_n%.*} token draftati, accettazione ${rate}%"
    awk -v r="$rate" 'BEGIN{exit !(r < 50)}' \
        && note "accettazione sotto il 50%: verifica che la testa MTP del checkpoint NON sia quantizzata" \
        || ok "accettazione nell'intervallo atteso (65-77%)"
else
    note "nessun token draftato. Se SPEC_CONFIG e' valorizzato, la testa MTP non"
    note "e' entrata in VRAM: vedi docs/troubleshooting.md (4,5x di velocita' persi)"
fi

# --------------------------------------------------------------------- verdetto
printf '\n\033[1m%d superati, %d falliti, %d avvisi\033[0m\n' "$pass" "$fail" "$warn"
[ "$fail" -eq 0 ]
