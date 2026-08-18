#!/usr/bin/env bash
#
# Scarica il checkpoint INT4 W4A16 di Qwen3.6-35B-A3B (MoE) in ./models.
# ~25,7 GB. Riprende i download interrotti; rieseguirlo salta i file
# completi.
#
# Repo pubblica, nessun token necessario. Se servisse:
#   HF_TOKEN=hf_xxx ./download-model.sh
#
# Per scaricare un checkpoint diverso senza toccare lo script:
#   REPO=QuantTrio/Qwen3.6-35B-A3B-AWQ ./scripts/download-model.sh
set -euo pipefail

REPO="${REPO:-Avesed/Qwen3.6-35B-A3B-INT4-W4A16}"
DEST="${DEST:-$(cd "$(dirname "$0")/.." && pwd)/models/$(basename "$REPO")}"
BASE="https://huggingface.co/${REPO}/resolve/main"

# md5 del chat template del checkpoint NVFP4 in ~/qwen38, cioe' la base da cui
# e' stato ricavato chat_template_compat.jinja aggiungendo l'alias
# reasoning_effort. Se il template di questo checkpoint e' identico, la patch
# vale ancora; se e' cambiato, il compat va rifatto.
TEMPLATE_MD5_NOTO="" # nessun riferimento: Qwen3.6 ha un template suo

mkdir -p "$DEST"
AUTH=()
[ -n "${HF_TOKEN:-}" ] && AUTH=(-H "Authorization: Bearer ${HF_TOKEN}")

say()  { printf '\n\033[1;35m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m!   %s\033[0m\n' "$*" >&2; }

# Elenco dei file dal manifest della repo: niente lista hardcoded che invecchia.
say "Elenco file di $REPO"
mapfile -t FILES < <(
    curl -sL --fail --retry 5 "${AUTH[@]}" \
        "https://huggingface.co/api/models/${REPO}?blobs=true" \
    | python3 -c '
import json, sys
d = json.load(sys.stdin)
for f in sorted(d["siblings"], key=lambda x: -(x.get("size") or 0)):
    name = f["rfilename"]
    if name.startswith(".git"):
        continue
    print(f"{name}\t{f.get('"'"'size'"'"') or 0}")
'
)
[ "${#FILES[@]}" -gt 0 ] || { echo "ERRORE: manifest vuoto" >&2; exit 1; }
printf '%s file da scaricare\n' "${#FILES[@]}"
df -h "$DEST" | tail -1

for entry in "${FILES[@]}"; do
    name="${entry%%$'\t'*}"
    want="${entry##*$'\t'}"
    out="${DEST}/${name}"
    mkdir -p "$(dirname "$out")"

    if [ -f "$out" ] && [ "$want" != "0" ] && [ "$(stat -c%s "$out")" = "$want" ]; then
        printf '  ok   %-46s %s byte\n' "$name" "$want"
        continue
    fi

    say "$name  ($(numfmt --to=iec --suffix=B "$want" 2>/dev/null || echo "$want B"))"
    curl -L --fail --retry 8 --retry-delay 5 --retry-all-errors \
         --continue-at - --progress-bar \
         "${AUTH[@]}" -o "$out" "${BASE}/${name}"

    if [ "$want" != "0" ]; then
        have="$(stat -c%s "$out")"
        [ "$have" = "$want" ] || {
            echo "ERRORE: $name incompleto ($have != $want). Rilancia lo script." >&2
            exit 1
        }
    fi
done

# I .safetensors iniziano con la lunghezza dell'header JSON seguita da '{':
# intercetta una pagina HTML di errore salvata al posto dei pesi.
for st in "$DEST"/*.safetensors; do
    [ -f "$st" ] || continue
    head -c 200 "$st" | grep -q '{"' || {
        echo "ERRORE: $(basename "$st") non sembra un safetensors valido." >&2
        exit 1
    }
done

# --- controlli specifici di questo checkpoint --------------------------------
say "Controlli"

python3 - "$DEST" <<'PY'
import json, os, sys
d = sys.argv[1]

cfg = json.load(open(os.path.join(d, "config.json")))
q = cfg.get("quantization_config") or cfg.get("text_config", {}).get("quantization_config") or {}
ign = q.get("ignore") or q.get("exclude") or []
print(f"  quantizzazione : {q.get('quant_method')} / {q.get('format')}")
for g, v in (q.get("config_groups") or {}).items():
    w = v.get("weights", {})
    att = "solo pesi" if not v.get("input_activations") else f"attivazioni {v['input_activations'].get('num_bits')} bit"
    print(f"    {g}: {w.get('num_bits')} bit {w.get('type')}, group_size {w.get('group_size')}, {att}")

mtp_escluso = any("mtp" in i.lower() for i in ign)
vis_escluso = any("visual" in i for i in ign)
print(f"  testa MTP      : {'in bf16 (speculative decoding possibile)' if mtp_escluso else 'QUANTIZZATA o assente'}")
print(f"  vision tower   : {'in bf16 (immagini possibili)' if vis_escluso else 'QUANTIZZATA'}")
if not mtp_escluso:
    print("  ! Senza testa MTP in bf16, lasciare SPEC_CONFIG vuoto in .env:", file=sys.stderr)
    print("    il draft partirebbe da pesi a 4 bit e accetterebbe quasi nulla.", file=sys.stderr)

# La testa MTP deve anche esistere davvero nei pesi.
idx = os.path.join(d, "model.safetensors.index.json")
if os.path.exists(idx):
    keys = json.load(open(idx))["weight_map"].keys()
    n = sum(1 for k in keys if "mtp" in k.lower())
    print(f"  tensori MTP    : {n} nei pesi")
PY

tpl="$DEST/chat_template.jinja"
if [ -f "$tpl" ]; then
    md5="$(md5sum "$tpl" | cut -d' ' -f1)"
    if [ "$md5" = "$TEMPLATE_MD5_NOTO" ]; then
        echo "  chat template  : identico a quello di ~/qwen38, il compat vale"
    else
        warn "chat template  : DIVERSO da quello di ~/qwen38 ($md5)."
        warn "                 chat_template_compat.jinja e' una patch di quello"
        warn "                 vecchio: confronta i due file e riporta l'alias"
        warn "                 reasoning_effort su questo, oppure svuota"
        warn "                 CHAT_TEMPLATE in .env per usare l'originale."
    fi
else
    echo "  chat template  : nessun file .jinja (e' dentro tokenizer_config.json)"
fi

say "Completato"
du -sh "$DEST"
ls -lh "$DEST"
