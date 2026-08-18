# Qwen3.6-35B-A3B su Radeon AI PRO R9700

[![ci](https://github.com/n3xtgentech/qwen36-moe-r9700/actions/workflows/ci.yml/badge.svg)](https://github.com/n3xtgentech/qwen36-moe-r9700/actions/workflows/ci.yml)
[![licenza: MIT](https://img.shields.io/badge/licenza-MIT-blue.svg)](LICENSE)

Container **vLLM su ROCm** tarato per servire **Qwen3.6-35B-A3B INT4 W4A16** — un
Mixture-of-Experts con 35B di parametri totali e ~3B attivi per token — come
endpoint OpenAI-compatibile.

**70,6 tok/s a stream singolo su una scheda RDNA4 da 32 GB.** Sono 4,5× lo stesso
modello senza speculative decoding, e 1,9× il Qwen3.8-27B denso sullo stesso
hardware. Ogni numero in questo repository è misurato sulla macchina descritta in
[docs/benchmarks.md](docs/benchmarks.md), con i JSON grezzi versionati in
[`results/`](results/).

🇬🇧 [English version](README.md)

## Cos'è

Il lavoro lo fanno quattro file: `docker-compose.yml` passa la GPU al container,
`.env` contiene tutte le manopole, `entrypoint.sh` le trasforma in una riga
`vllm serve` e sceglie la GPU giusta, `scripts/download-model.sh` scarica e
verifica il checkpoint. Niente è cotto dentro un'immagine, quindi cambiare la
taratura è un riavvio, non una ricostruzione.

```bash
git clone https://github.com/n3xtgentech/qwen36-moe-r9700
cd qwen36-moe-r9700
cp .env.example .env      # poi leggilo: i commenti SONO la documentazione
make download             # ~25,7 GB, ripartibile, con verifica del checkpoint
make pull && make up
make health
```

Servono il driver kernel `amdgpu` e Docker. **ROCm non va installato sull'host**:
tutto lo userspace sta dentro l'immagine.

## Perché un MoE su questa GPU in particolare

RDNA4 accelera nativamente BF16/FP16, FP8 e INT8 — **non il 4 bit**. Ogni peso a
4 bit va dequantizzato prima della moltiplicazione, e **quel costo si paga per
peso, non per token**. Un modello che attiva 3B di pesi invece di 27B paga circa
9 volte meno dequantizzazione per token.

Non è un risultato di taratura, è un cambio di forma. Sul 27B denso avevamo
spremuto kernel e speculative decoding fino a 36,7 tok/s; cambiare modello ha
quasi raddoppiato quel numero senza toccare nient'altro.

Il MoE è anche molto più economico in memoria:

|  | 27B denso | 35B-A3B MoE |
|---|---|---|
| Layer | 64 (16 full + 48 DeltaNet) | 40 (10 full + 30 DeltaNet) |
| kv head / head_dim | 4 / 256 | 2 / 256 |
| **KV per token (fp8)** | 32 KiB | **10 KiB** |
| **Stato DeltaNet per sequenza** | ~144 MiB | **~63 MiB** |
| Esperti | — | 256, 8 attivi per token |

## Perché questo checkpoint

`Avesed/Qwen3.6-35B-A3B-INT4-W4A16` (25,7 GB), scelto fra cinque varianti a 4 bit
guardando **l'index dei pesi, non i file di config**. La differenza non era
accademica:

| Candidato | Formato | Dichiara MTP esclusa | Tensori MTP **quantizzati nei pesi** |
|---|---|---|---|
| `cyankiwi/…-AWQ-4bit` | AWQ nativo | no | — |
| `FenomAI/…-AWQ-4bit` | compressed-tensors | **sì** | **1.536** |
| `QuantTrio/…-AWQ` (il più scaricato) | AWQ nativo | sì | — |
| `mattbucci/…-AWQ-CT`, `88plug/…-W4A16` | compressed-tensors | no | — |
| **`Avesed/…-INT4-W4A16`** | compressed-tensors | sì | **0** |

- **FenomAI dichiara la testa MTP preservata e ne ha 1.536 tensori quantizzati a
  4 bit.** Il draft sarebbe partito da pesi degradati, perdendo in silenzio la
  leva che qui vale 4,5×.
- Gli AWQ **nativi** (non `compressed-tensors`) prendono un percorso kernel
  diverso da quello ottimizzato nell'immagine community.
- Quello scelto ha 19 tensori MTP, **zero quantizzati**, in un
  `mtp.safetensors` dedicato da 1,6 GB, vision tower intatta e `group_size 32` —
  lo stesso del 27B denso, quindi il kernel RDNAHybrid lo accetta di sicuro.

`scripts/download-model.sh` rifà questi controlli a ogni scaricamento, e
fallisce in modo esplicito invece di servire un checkpoint con la testa di draft
quantizzata.

## Prestazioni misurate

`scripts/bench.py`, prompt da ~512 token, 200 token di output, dopo
riscaldamento. Metodologia completa e avvertenze in
[docs/benchmarks.md](docs/benchmarks.md).

| Configurazione | slot | conc 1 | conc 4 | conc 16 | contesto |
|---|---|---|---|---|---|
| MoE senza MTP | 16 | 15,7 | 54,0 | **149,3** | 131k |
| **MoE + MTP ← in uso** | 4 | **70,6** | **162,4** | — | 131k |
| 27B denso, la sua config migliore | 4 | 36,7 | 74,5 | 71,6 | 98k |
| *RTX 5090 con NVFP4 nativo (riferimento)* | 16 | *130* | — | *~790* | *131k* |

Verifica in uso reale: 68,7 tok/s, tool calling funzionante, MTP attivo (222
token di draft, 145 accettati). Pool KV 2,29 GiB → **178.895 token**,
concorrenza 1,36× a lunghezza piena, VRAM 29.353/32.624 MiB.

**Le configurazioni utili sono due, perché nessuna vince su tutto:**

- **latenza** (in uso): MTP acceso, 4 slot, util 0.96 → 70,6 tok/s a un utente
- **throughput**: MTP spento, 16 slot, util 0.92 → 149,3 tok/s aggregati a 16

Il passaggio è una riga di `.env` in entrambe le direzioni, documentata sul posto.

## Il vincolo che governa tutto: 32 GB

Ogni leva che accelera costa VRAM, e la VRAM si converte in slot oppure in
contesto. Tutti i fallimenti incontrati montando questa configurazione sono stati
errori di memoria, mai incompatibilità:

| Tentativo | Errore | Rimedio |
|---|---|---|
| MoE + MTP, 16 slot, util 0.92 | KV disponibile 0,03 GiB | 4 slot + util 0.96 |
| 27B denso, immagine community, 131k | KV 3,3 GiB, ne servivano 4,16 | contesto 98k |
| 27B denso community + MTP, 16 slot | KV 1,49 GiB, ctx max 25.600 | 4 slot |

Il conto da rifare quando si cambia qualcosa: **~63 MiB per slot** (stato
DeltaNet), **~10 KiB per token** di contesto (KV in fp8), **2,81 GiB** per la
testa MTP, **~1,3 GiB** per ogni 4 punti di `GPU_MEM_UTIL`. Svolto per esteso in
[docs/tuning.md](docs/tuning.md).

## Installazione

```bash
# 1. Checkpoint (~25,7 GB). Ripartibile, rieseguibile, verifica la testa MTP.
make download

# 2. Immagine vLLM community per gfx1201
make pull

# 3. Avvio (un solo modello per volta può stare in VRAM: ferma gli altri)
make up

# 4. Verifica
make health
make smoke
```

Il primo avvio richiede ~3,5 minuti: 24 GB su un link PCIe x4, più i kernel
Triton dei layer DeltaNet e MoE compilati a runtime. I successivi sono più rapidi
grazie alla `cache/` persistita.

## Configurazione

Tutto sta in `.env`, e i commenti lì dentro portano il ragionamento. I tre valori
che vanno cambiati insieme:

```dotenv
MAX_MODEL_LEN=131072     # il nativo è 262144: alzarlo costa la testa MTP
MAX_NUM_SEQS=4           # 4 invece di 16 libera 12 × 63 MiB di stati DeltaNet
GPU_MEM_UTIL=0.96        # verificato con una richiesta reale da 87.533 token
```

`GPU_MEM_UTIL=0.96` è aggressivo di proposito e lascia poco margine. Abbassandolo
la testa MTP da 2,81 GiB non entra più: il server parte comunque, solo 4,5 volte
più lento. `make test` fallisce se questi valori escono dall'intervallo
documentato.

Due valori da rivedere prima di esporre l'endpoint: `API_KEY` è vuota (nessuna
autenticazione) e `BIND_ADDR` è `0.0.0.0`. Vedi [SECURITY.md](SECURITY.md).

## Differenze di comportamento rispetto a Qwen3.8

Qwen3.6 controlla il ragionamento con **`enable_thinking`** e i marcatori
`/think`, `/no_think` — **non con `reasoning_effort`**, che è arrivato col 3.8:

```jsonc
// acceso: è il predefinito
// spento:
"chat_template_kwargs": {"enable_thinking": false}
```

`reasoning_effort` non dà errore: il template di Qwen3.6 non lo contiene affatto,
quindi viene ignorato in silenzio, e la patch `chat_template_compat.jinja` che
serve al setup 3.8 **qui non serve**. Ma il reasoning è acceso/spento, non a
quattro livelli: un client che modulava l'effort non può più farlo.

`REASONING_PARSER=qwen3` e `TOOL_CALL_PARSER=qwen3_xml` restano invariati:
restare in famiglia Qwen è la ragione principale per cui si è scelto questo
modello e non `gemma-4-26B-A4B`, che su questa scheda è più veloce ma richiede di
rifare template e parser.

## Kernel effettivamente in uso

| Componente | Kernel |
|---|---|
| Esperti MoE (la gran parte dei pesi) | `CompressedTensorsWNA16MoEMethod` → `TritonWNA16Experts`, backend `TRITON` |
| Gated DeltaNet (30 layer) | `Triton/FLA GDN prefill kernel` |

Nota che gli esperti passano dal **backend MoE Triton generico**, non da un
kernel tarato per RDNA. Il `RDNAHybridW4A16LinearKernel` che sul 27B denso vale
2,1× agisce sui layer *lineari*, che qui sono una frazione dei pesi. **Il
vantaggio di questo modello viene dai pesi attivi in meno, non da kernel
migliori** — quindi se comparisse un kernel MoE tarato per RDNA, qui c'è ancora
margine.

## Test

```bash
make lint              # shellcheck, yamllint, docker compose config
make test              # test unitari: senza GPU, senza pesi, senza ROCm
make test-integration  # contro un endpoint in esecuzione
python3 tests/_harness.py   # self-check con la sola libreria standard
```

La suite unitaria esegue davvero `entrypoint.sh` contro un finto `vllm` messo su
`PATH` e verifica gli argomenti che avrebbe passato — così un flag sbagliato
fallisce in CI e non in produzione. Falsifica anche la topologia KFD per
dimostrare che la selezione della GPU prende la R9700 discreta e mai l'iGPU 890M,
in qualunque ordine il kernel le enumeri. Vedi [tests/](tests/).

## Struttura del repository

| Percorso | Ruolo |
|---|---|
| `docker-compose.yml` | servizio, passaggio GPU ROCm, volumi, healthcheck |
| `.env.example` | tutte le leve, con i conti di memoria nei commenti |
| `entrypoint.sh` | scelta della GPU + costruzione della riga `vllm serve` |
| `scripts/download-model.sh` | scarica e verifica il checkpoint (testa MTP inclusa) |
| `scripts/bench.py` | banco di concorrenza, stesse colonne dei repo gemelli |
| `scripts/compare-configs.sh` | ricrea il container su più configurazioni e misura |
| `scripts/smoke-test.sh` | verifica funzionale di un endpoint attivo |
| `results/` | misure grezze dietro ogni numero della documentazione |
| `docs/` | ragionamento sulla taratura, banchi, risoluzione dei problemi |

## Repository correlati

Tre repository gemelli, stessa struttura e stessa metodologia di misura:

- [`qwen38-27b-r9700`](https://github.com/n3xtgentech/qwen38-27b-r9700) — Qwen3.8-27B denso sulla stessa scheda; da lì viene la scoperta del kernel che vale 2,1×
- [`qwen38-27b-5090`](https://github.com/n3xtgentech/qwen38-27b-5090) — lo stesso modello su RTX 5090 con NVFP4 nativo, il riferimento di prestazioni
- [`muse-glimmer-5090`](https://github.com/n3xtgentech/muse-glimmer-5090) — llama.cpp con vision e speculative decoding DFlash

## Licenza

MIT — vedi [LICENSE](LICENSE).

Alessio Giustini <info@n3xtgentech.it> — Next Gen Technologies Italia,
[www.n3xtgentech.it](https://www.n3xtgentech.it)
