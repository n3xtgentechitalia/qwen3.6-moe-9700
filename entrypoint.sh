#!/usr/bin/env bash
#
# Costruisce la riga di comando di `vllm serve` dai valori in .env e sceglie
# quale delle due GPU AMD usare.
# Montato dentro il container: modificarlo NON richiede ricostruire immagini.
set -euo pipefail

log()  { printf '\033[1;35m[qwen36-moe]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[qwen36-moe]\033[0m %s\n' "$*" >&2; }

MODEL="${MODEL:-/models/Qwen3.6-35B-A3B-INT4-W4A16}"
ALIAS="${ALIAS:-qwen3.6-35b-a3b}"
PORT=8000
# Percorso della topologia KFD. Sovrascrivibile solo per i test: in produzione
# non va toccato. `sort -V` sull'intero path e' voluto — ordina node2 prima di
# node10 e non dipende dalla profondita' della directory.
KFD_NODES="${KFD_NODES:-/sys/class/kfd/kfd/topology/nodes}"

[ -d "$MODEL" ] || { warn "modello non trovato in $MODEL"; exit 1; }

# ---------------------------------------------------------------------------
# Scelta della GPU.
#
# Su questa macchina i nodi KFD sono due: la R9700 discreta (gfx1201) e l'iGPU
# 890M dello Strix Halo (gfx1150). vLLM prende il device HIP 0 e basta, quindi
# se l'ordine cambiasse finirebbe sull'iGPU — 4 GB di VRAM condivisa e nessuna
# speranza di caricare 21 GB di pesi. Meglio risolvere l'indice guardando la
# topologia invece di fidarsi dell'ordine.
#
# gfx_target_version e' codificato come MAJ*10000 + MIN*100 + STEP:
# gfx1201 -> 120001, gfx1150 -> 110500.
# ---------------------------------------------------------------------------
scegli_gpu() {
    local want="${GPU_ARCH:-gfx1201}"

    # Indice numerico esplicito: nessuna ricerca.
    if [[ "$want" =~ ^[0-9]+$ ]]; then
        log "GPU:       indice $want forzato da GPU_ARCH"
        export HIP_VISIBLE_DEVICES="$want"
        return 0
    fi

    local id="${want#gfx}" target
    if [ "${#id}" = 4 ]; then
        target=$(( 10#${id:0:2} * 10000 + 10#${id:2:1} * 100 + 16#${id:3:1} ))
    else
        warn "GPU_ARCH='$want' non interpretabile: uso il device 0"
        export HIP_VISIBLE_DEVICES=0
        return 0
    fi

    local dir idx=0 trovato="" nodi=0
    log "GPU:       cerco $want (gfx_target_version $target) fra i nodi KFD"
    # Ordine numerico, non lessicografico: node10 non deve venire prima di node2.
    while IFS= read -r dir; do
        local props="$dir/properties"
        [ -r "$props" ] || continue
        local simd gfx
        simd="$(awk '/^simd_count /{print $2; exit}' "$props" 2>/dev/null || true)"
        # simd_count 0 = nodo CPU, non e' una GPU e HIP non lo conta.
        [ -n "$simd" ] && [ "$simd" -gt 0 ] 2>/dev/null || continue
        gfx="$(awk '/^gfx_target_version /{print $2; exit}' "$props" 2>/dev/null || true)"
        nodi=$((nodi + 1))
        if [ "$gfx" = "$target" ] && [ -z "$trovato" ]; then
            trovato="$idx"
            log "             device HIP $idx -> gfx_target_version $gfx  (simd $simd)  <== scelta"
        else
            log "             device HIP $idx -> gfx_target_version $gfx  (simd $simd)"
        fi
        idx=$((idx + 1))
    done < <(find "$KFD_NODES" -mindepth 1 -maxdepth 1 -type d 2>/dev/null \
             | sort -V)

    if [ "$nodi" = 0 ]; then
        warn "nessun nodo GPU in $KFD_NODES: /dev/kfd non e' passato al"
        warn "container, o amdgpu non e' caricato sull'host. Controlla i"
        warn "'devices:' del compose e 'lspci -k -s c7:00.0' sull'host."
        exit 1
    fi

    if [ -z "$trovato" ]; then
        warn "$want non trovato fra i $nodi nodi GPU visibili: uso il device 0."
        warn "Se e' quello sbagliato, imposta GPU_ARCH con l'indice giusto."
        trovato=0
    fi
    export HIP_VISIBLE_DEVICES="$trovato"
}

scegli_gpu

# ---------------------------------------------------------------------------
# Ambiente ROCm
# ---------------------------------------------------------------------------
[ "${HIP_DEBUG:-0}" = 1 ] && {
    warn "HIP_DEBUG attivo: kernel serializzati, molto piu' lento. Solo per debug."
    export AMD_SERIALIZE_KERNEL=3 HIP_LAUNCH_BLOCKING=1
}

log "modello:   $MODEL ($(du -sh "$MODEL" 2>/dev/null | cut -f1))"
log "vllm:      $(vllm --version 2>/dev/null || echo 'versione ignota')"
# La versione ROCm non sta nello stesso posto in tutte le immagini: in questa
# (rocm/vllm 7.14) /opt/rocm/.info/version non esiste. Provo i posti noti, e in
# ultima istanza me la faccio dire da hipconfig.
log "rocm:      $(cat /opt/rocm/.info/version /opt/rocm/share/doc/rocm-core/version 2>/dev/null | head -1 \
                 || hipconfig --version 2>/dev/null \
                 || echo 'non trovata (la riga torch qui sotto la riporta comunque)')"
log "torch:     $(python3 -c 'import torch; print(torch.__version__, "hip", torch.version.hip)' 2>/dev/null || echo 'non interrogabile')"
log "HIP dev:   $HIP_VISIBLE_DEVICES"
log "env ROCm:  triton_fa=${VLLM_USE_TRITON_FLASH_ATTN:-<default>} aiter=${VLLM_ROCM_USE_AITER:-<default>} hipblaslt=${TORCH_BLAS_PREFER_HIPBLASLT:-<default>}"

ARGS=(
    serve "$MODEL"
    --served-model-name "$ALIAS"
    --host 0.0.0.0 --port "$PORT"
    --max-model-len "${MAX_MODEL_LEN:-131072}"
    --max-num-seqs "${MAX_NUM_SEQS:-16}"
    --gpu-memory-utilization "${GPU_MEM_UTIL:-0.90}"
)

# --- KV cache -----------------------------------------------------------------
if [ -n "${KV_CACHE_DTYPE:-}" ]; then
    ARGS+=(--kv-cache-dtype "$KV_CACHE_DTYPE")
    log "kv cache:  $KV_CACHE_DTYPE"
else
    log "kv cache:  default del modello (bf16, il doppio di spazio per token)"
fi

# --- backend dell'attenzione (specifico di ROCm) -------------------------------
if [ -n "${ATTENTION_BACKEND:-}" ]; then
    ARGS+=(--attention-backend "$ATTENTION_BACKEND")
    log "attn:      $ATTENTION_BACKEND"
else
    log "attn:      scelta automatica di vLLM"
fi

# --- graph HIP e torch.compile ------------------------------------------------
if [ "${ENFORCE_EAGER:-0}" = 1 ]; then
    ARGS+=(--enforce-eager)
    warn "ENFORCE_EAGER=1: nessun graph HIP. Piu' lento, ma evita i freeze in"
    warn "cattura dei graph noti su RDNA4."
fi

# --- speculative decoding (testa MTP dentro il checkpoint) --------------------
if [ -n "${SPEC_CONFIG:-}" ]; then
    ARGS+=(--speculative-config "$SPEC_CONFIG")
    log "MTP:       $SPEC_CONFIG"
else
    log "MTP:       disattivato (SPEC_CONFIG vuoto)"
fi

# --- template di chat ---------------------------------------------------------
if [ -n "${CHAT_TEMPLATE:-}" ]; then
    if [ -f "$CHAT_TEMPLATE" ]; then
        ARGS+=(--chat-template "$CHAT_TEMPLATE")
        log "template:  $CHAT_TEMPLATE"
    else
        warn "template $CHAT_TEMPLATE non trovato: uso quello del checkpoint"
    fi
fi

# --- reasoning e tool calling -------------------------------------------------
[ -n "${REASONING_PARSER:-}" ] && ARGS+=(--reasoning-parser "$REASONING_PARSER")
if [ -n "${TOOL_CALL_PARSER:-}" ]; then
    ARGS+=(--enable-auto-tool-choice --tool-call-parser "$TOOL_CALL_PARSER")
fi

# --- rete ---------------------------------------------------------------------
if [ -n "${API_KEY:-}" ]; then
    ARGS+=(--api-key "$API_KEY")
    log "auth:      API key attiva"
else
    warn "nessuna API key: l'endpoint e' aperto a chiunque raggiunga questa"
    warn "macchina in rete. Imposta API_KEY nel file .env per chiuderlo."
fi

# shellcheck disable=SC2206
[ -n "${EXTRA_ARGS:-}" ] && ARGS+=(${EXTRA_ARGS})

log "comando finale:"
printf '  vllm'; printf ' %q' "${ARGS[@]}"; printf '\n\n'

exec vllm "${ARGS[@]}"
