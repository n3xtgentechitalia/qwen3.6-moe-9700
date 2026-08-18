#!/usr/bin/env bash
#
# Confronta i kernel GEMM disponibili per i pesi INT4 su gfx1201.
#
# Il Triton W4A16 scelto da `auto` nell'immagine ufficiale rende 6,3 tok/s a
# stream singolo, contro i 130 della 5090 con NVFP4: la GPU sta al 100% e a 3,15
# GHz, quindi il problema è il kernel, non l'hardware. Su ROCm vLLM ne ammette
# quattro (RDNA3W4A16, Triton, Conch, Exllama) e ne restano due non provati; in
# più esiste una build community compilata per gfx1201.
#
# Ogni prova: riscrive .env, ricrea il container, aspetta /health, riscalda,
# misura. Alla fine ripristina il .env di partenza.
#
#   ./prova-kernel.sh                 tutte le prove
#   ./prova-kernel.sh exllama conch   solo quelle indicate
set -uo pipefail
cd "$(dirname "$0")/.."   # tutti i comandi girano dalla radice del repo

UFFICIALE="rocm/vllm:rocm7.14.0_rdna_ubuntu24.04_py3.14_pytorch_2.11.0_vllm_0.23.0"
COMMUNITY="kyuz0/vllm-therock-gfx1201:rocm7.14.0-torch2.11.0-vllm0.27.1"
RISULTATI="risultati-kernel.txt"

cp .env .env.prima-delle-prove
ripristina() {
    printf '\n\033[1;36m==> Ripristino .env\033[0m\n'
    mv .env.prima-delle-prove .env
    docker compose up -d --force-recreate >/dev/null 2>&1 || true
}
trap ripristina EXIT

# imposta CHIAVE VALORE dentro .env, sostituendo la riga esistente
imposta() {
    local k="$1" v="$2"
    if grep -qE "^${k}=" .env; then
        python3 - "$k" "$v" <<'PY'
import sys, re, pathlib
k, v = sys.argv[1], sys.argv[2]
p = pathlib.Path(".env")
p.write_text(re.sub(rf"^{re.escape(k)}=.*$", f"{k}={v}", p.read_text(), flags=re.M))
PY
    else
        printf '%s=%s\n' "$k" "$v" >> .env
    fi
}

# Il compose ha `restart: unless-stopped`: un container che muore all'avvio viene
# rilanciato e lo stato resta `running` per sempre. Guardare solo lo stato non
# distingue un avvio lento da un ciclo di riavvii, quindi qui si controllano
# anche il contatore dei riavvii e i messaggi fatali nei log.
FATALI='Engine core initialization failed|Failed to find a kernel|EngineDeadError|No available memory for the cache blocks|is larger than the maximum number of tokens'

riavvii() { docker inspect -f '{{.RestartCount}}' qwen36-moe 2>/dev/null || echo 0; }

aspetta_health() {
    local max="${1:-180}" base
    base="$(riavvii)"
    for _ in $(seq 1 "$max"); do
        curl -sf -m 3 localhost:8080/health >/dev/null 2>&1 && return 0

        local stato; stato="$(docker inspect -f '{{.State.Status}}' qwen36-moe 2>/dev/null)"
        [ "$stato" = running ] || { MOTIVO="container uscito ($stato)"; return 1; }

        if [ "$(( $(riavvii) - base ))" -ge 1 ]; then
            MOTIVO="ciclo di riavvii ($(riavvii) totali)"
            return 1
        fi
        if docker logs --tail 400 qwen36-moe 2>&1 | grep -qE "$FATALI"; then
            MOTIVO="$(docker logs --tail 400 qwen36-moe 2>&1 | grep -oE "$FATALI" | tail -1)"
            return 1
        fi
        sleep 5
    done
    MOTIVO="scaduto il tempo di attesa"
    return 1
}

riscalda() {
    for _ in 1 2; do
        curl -s -o /dev/null -m 240 localhost:8080/v1/chat/completions \
            -H 'Content-Type: application/json' \
            -d '{"model":"qwen3.6-35b-a3b","messages":[{"role":"user","content":"Conta da 1 a 30."}],"max_tokens":150,"temperature":1.0,"reasoning_effort":"low"}'
    done
}

prova() {
    local nome="$1" immagine="$2" extra="$3" altri="${4:-}"
    MOTIVO=""
    printf '\n\033[1;36m========== %s ==========\033[0m\n' "$nome"
    printf '  immagine : %s\n  extra    : %s\n' "${immagine##*:}" "${extra:-<nessuno>}"

    # Ripartire SEMPRE dal .env pulito: `imposta` sovrascrive solo le chiavi che
    # la prova dichiara, quindi senza questo azzeramento i valori della prova
    # precedente restano e falsano la successiva (accaduto il 18 ago 2026: una
    # prova "ufficiale" ha girato con 98k e util 0.94 ereditati dalla community).
    cp .env.prima-delle-prove .env

    imposta VLLM_IMAGE "$immagine"
    imposta EXTRA_ARGS "$extra"

    # Impostazioni .env aggiuntive, formato "CHIAVE=VALORE;CHIAVE=VALORE".
    if [ -n "$altri" ]; then
        local kv
        while IFS= read -r kv; do
            [ -n "$kv" ] || continue
            imposta "${kv%%=*}" "${kv#*=}"
            printf '  env      : %s\n' "$kv"
        done < <(tr ';' '\n' <<<"$altri")
    fi

    # `down` e non `up --force-recreate`: azzera il contatore dei riavvii, che è
    # come si riconosce un ciclo di crash nella prova successiva.
    docker compose down >/dev/null 2>&1
    docker compose up -d >/dev/null 2>&1
    if ! aspetta_health 200; then
        printf '  \033[1;31mNON PARTE\033[0m — %s\n' "$MOTIVO"
        docker logs --tail 400 qwen36-moe 2>&1 \
            | grep -E 'cannot implement due to|ValueError|RuntimeError|NotImplementedError' \
            | sort -u | head -6 | sed 's/^/    /'
        { printf '\n### %s\nNON PARTE: %s\n' "$nome" "$MOTIVO"
          docker logs --tail 400 qwen36-moe 2>&1 | grep -E 'cannot implement due to' | sort -u
        } >> "$RISULTATI"
        return 1
    fi

    # Quale kernel ha scelto davvero.
    local kernel
    kernel="$(docker compose logs 2>&1 | grep -oE '(Using )?[A-Za-z0-9]+LinearKernel' | tail -1)"
    printf '  kernel   : %s\n' "${kernel:-?}"

    riscalda
    printf '  misura...\n'
    local out
    out="$(python3 scripts/bench.py --levels 1,4,16 --prompt-tokens 512 --max-tokens 200 \
           --effort medium --label "$nome" 2>&1)"
    echo "$out" | sed 's/^/    /'

    {
        printf '\n### %s\n' "$nome"
        printf 'immagine: %s\nextra: %s\nkernel: %s\n' "$immagine" "${extra:-<nessuno>}" "${kernel:-?}"
        echo "$out"
    } >> "$RISULTATI"
}

: > "$RISULTATI"
printf 'Confronto kernel INT4 su R9700 (gfx1201) — %s\n' "$(date -Is)" >> "$RISULTATI"

QUALI=("$@")
[ "${#QUALI[@]}" -eq 0 ] && QUALI=(conch exllama-fp16 community)

for q in "${QUALI[@]}"; do
    case "$q" in
        conch)     prova "ufficiale + conch"    "$UFFICIALE" "--linear-backend conch" ;;
        triton)    prova "ufficiale + triton"   "$UFFICIALE" "--linear-backend triton" ;;
        # Exllama rifiuta bf16 ("only supports float16 activations"), quindi
        # l'unico modo di provarlo è forzare le attivazioni a fp16. Il modello è
        # addestrato in bf16: fp16 ha esponente più corto e può andare in
        # overflow, per questo è una prova, non una configurazione consigliata.
        exllama-fp16) prova "ufficiale + exllama (fp16)" "$UFFICIALE" \
                          "--linear-backend exllama --dtype float16" ;;
        exllama)   prova "ufficiale + exllama"  "$UFFICIALE" "--linear-backend exllama" ;;
        community) prova "community gfx1201"    "$COMMUNITY" "" ;;
        # La build community consuma piu' VRAM dell'ufficiale: con 131072 si
        # ferma da sola dicendo "estimated maximum model length is 101920".
        # 98304 sta sotto quella soglia con margine.
        community-98k) prova "community gfx1201 (ctx 98k)" "$COMMUNITY" "" \
                           "MAX_MODEL_LEN=98304" ;;
        community-98k-mtp) prova "community gfx1201 (ctx 98k + MTP)" "$COMMUNITY" "" \
                           'MAX_MODEL_LEN=98304;SPEC_CONFIG={"method":"qwen3_5_mtp","num_speculative_tokens":3}' ;;
        ufficiale-mtp) prova "ufficiale + MTP" "$UFFICIALE" "" \
                           'SPEC_CONFIG={"method":"qwen3_5_mtp","num_speculative_tokens":3}' ;;
        # community + MTP non parte con 16 slot: lascia 1,49 GiB di KV. Gli stati
        # DeltaNet costano ~144 MiB per sequenza, quindi 16 -> 4 slot libera
        # ~1,7 GiB; piu' 0.94 di utilizzo. Per un uso a utente singolo 4 bastano.
        community-mtp-4seq) prova "community + MTP (4 slot, util 0.94)" "$COMMUNITY" "" \
                           'MAX_MODEL_LEN=98304;MAX_NUM_SEQS=4;GPU_MEM_UTIL=0.94;SPEC_CONFIG={"method":"qwen3_5_mtp","num_speculative_tokens":3}' ;;
        ufficiale-mtp-4seq) prova "ufficiale + MTP (4 slot)" "$UFFICIALE" "" \
                           'MAX_NUM_SEQS=4;SPEC_CONFIG={"method":"qwen3_5_mtp","num_speculative_tokens":3}' ;;
        # Meno slot non velocizzano una singola richiesta: liberano memoria. Con
        # 2 slot si prova a ricomprare il contesto pieno, che e' l'unico prezzo
        # ancora pagato dalla configurazione migliore.
        community-mtp-2seq-131k) prova "community + MTP (2 slot, 131k, util 0.96)" "$COMMUNITY" "" \
                           'MAX_MODEL_LEN=131072;MAX_NUM_SEQS=2;GPU_MEM_UTIL=0.96;SPEC_CONFIG={"method":"qwen3_5_mtp","num_speculative_tokens":3}' ;;
        community-mtp-2seq) prova "community + MTP (2 slot, 98k)" "$COMMUNITY" "" \
                           'MAX_MODEL_LEN=98304;MAX_NUM_SEQS=2;GPU_MEM_UTIL=0.94;SPEC_CONFIG={"method":"qwen3_5_mtp","num_speculative_tokens":3}' ;;
        *) printf 'prova sconosciuta: %s\n' "$q" >&2 ;;
    esac
done

printf '\n\033[1;36m==> Riepilogo in %s\033[0m\n' "$RISULTATI"
grep -E '^###|^   1 |^   4 |^  16 |NON PARTE' "$RISULTATI"
