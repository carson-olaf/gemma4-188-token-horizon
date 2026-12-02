# The 188-Token Horizon (`HORIZON` / `LOCK-4M`)

**Pre-registered protocol & locked deterministic verifier for training-free 15× context extension (`256K → 3.93M`) on open-weights `google/gemma-4-26B-A4B-it` on one GPU, audited head-to-head against commercial 4M-native `SubQ Savant 1.4`.**

[![Open In Colab (E4B 128K -> 1M Dress Rehearsal)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/carson-olaf/gemma4-188-token-horizon/blob/main/colab_e4b_rehearsal.ipynb)

- **Locked pre-registration (`prereg.json`) canonical SHA-256:** `bb6b8917e3eb9fe075d83865e0bb21f630b7001d2cc531e6d82ac53f403b6403`
- **Status:** Pre-registered before any cloud GPU or comparator API execution.

---

## Core Architectural Discovery

Inspecting `google/gemma-4-26B-A4B-it` (`config.json`) and Hugging Face `transformers` (`_compute_proportional_rope_parameters`) / `vLLM` (`Gemma4RotaryEmbedding`) reveals an unpublicized property of Gemma 4's global attention layers:

- **Only 5 global attention layers out of 30** (`[5, 11, 17, 23, 29]`), with `num_global_key_value_heads = 2`, `global_head_dim = 512`, `attention_k_eq_v = True`, and `sliding_window = 1024` on the remaining 25 layers.
- Global layers use **proportional RoPE (`p-RoPE`)** with `partial_rotary_factor = 0.25` and `rope_theta = 1,000,000`, dividing frequency exponents by the **full `head_dim = 512`** (not `rotary_dim = 128`):

$$\omega_i = 1000000^{-2i / 512}, \quad i \in \{0, \dots, 63\}, \qquad \omega_{64 \dots 255} = 0$$

1. **Slowest global rotary wavelength = `188.25 tokens`** ($\lambda_{\max} = 2\pi \cdot 10^{6 \cdot 126 / 512} \approx 188.2532$).
2. **75% of every global head (`384 / 512` dims) is pure NoPE** (exact indices `[64:256] ∪ [320:512]` in Neox `rotate_half` layout).
3. All 25 sliding layers only ever see relative offsets `≤ 1024`.
4. **Consequence:** Beyond 188 tokens, Gemma 4 sees **zero out-of-distribution rotary angles**. Its 256K cliff is **softmax dilution**, not positional OOD—and its 5-layer global KV cache is only `10–20 KB/token` (`37.5–75.0 GB` at `3.93M` tokens in `bf16`), fitting a full `3.93M` run on **one B200 (192 GB) or H200 (141 GB)**.

### One-Line Surgical Patch (`HORIZON`)

Applied **only** to post-RoPE queries `q` in the 5 global layers (`head_size == 512`, leaving `K`, `V`, and all 25 sliding layers untouched):

$$s(p) = \begin{cases} 1 & p + 1 \le L_0 \\ 1 + \alpha \ln\!\left(\frac{p + 1}{L_0}\right) & p + 1 > L_0 \end{cases}, \qquad L_0 = 262{,}144$$

- **Bit-identical (`max |Δ| == 0.0`)** everywhere inside the trained 256K window.
- `α ∈ {0.05, 0.10, 0.15, 0.20, 0.30}` is frozen strictly on the held-out calibration split (`PG-19 validation` at `1M`) before evaluating the locked test split (`PG-19 test`).

### Prior-Art Attribution

Logarithmic attention-logit temperature scaling itself is established prior art—including **Llama 4 `iRoPE`** inference-time attention temperature scaling, **SSMax** (scalable softmax), **YaRN** attention temperature scaling, NoPE temperature scaling (`arXiv:2404.12224`), and scale-invariant attention (`arXiv:2505.17083`). The contribution here is specifically the **188.25-token `p-RoPE` + `75%` NoPE + `10–20 KB/tok` 5-layer global KV architectural audit of Gemma 4**, the bit-exact in-window `vLLM` `Gemma4RotaryEmbedding` runtime proof, and the pre-registered `LOCK-4M` head-to-head against a commercial 4M-native model.

---

## Locked Benchmark (`LOCK-4M`) & Pre-Registered Verdicts

Every prompt asks 16 deterministic exact-match questions (`12 MK-NIAH` with single-component near-miss decoys + `4 VT2` two-hop variable-tracking chains separated by `≥ 0.25·L`), formatted strictly as `Q<k>: <7 digits>` (zero LLM-as-judge, zero substring credit).

| Verdict | Exit Code | Requirement |
|---|---|---|
| `BREAKTHROUGH` | `0` | `T` at `3.93M` (`LMAX`): overall EM `≥ 0.80` (`MK-NIAH ≥ 0.85`, `VT2 ≥ 0.60`), retention vs `128K` `≥ 0.85`, paired `T - B0` at `2M` `≥ +0.30` (exact McNemar `p < 1e-3`), exact `0.0` in-window diff, `α` locked from `cal`. |
| `NATIVE_EXTRAPOLATION` | `0` | Unpatched `B0` itself passes `≥ 0.80` at `2M` and `3.93M` with `≥ 0.85` retention. |
| `PARTIAL` / `FAIL` | `1` | Otherwise (or early-aborted at kill-switches `K1`/`K2`/`K3` within `≤ 1.7 GPU-h`). |
| `INTEGRITY_FAIL` | `2` | Any hash mismatch, tampered `α`, duplicate/missing row, or inconsistent model/tokenizer revision. |

### External 4M-Native Comparator Compliance (`SubQ Savant 1.4`)

Checked against `https://subq.ai/terms` (Effective Date: November 16, 2026) and `https://subq.ai/usage-policy` (Section 2.4):
- Subquadratic's Terms contain **no anti-benchmarking clause**.
- Usage Policy §2.4 prohibits using SubQ outputs to *train, fine-tune, distill, develop, or improve* any ML model. Accordingly, `SubQ Savant 1.4` is invoked **strictly as an independent post-lock test comparator** after `HORIZON` and `α` are completely frozen—never for calibration, tuning, or development.

---

## Repository Layout

- [`prereg.json`](prereg.json) — Locked pre-registration (`SHA-256: bb6b8917e3eb9fe075d83865e0bb21f630b7001d2cc531e6d82ac53f403b6403`).
- [`horizon_core.py`](horizon_core.py) — Proportional-RoPE auditor (`188.2532` tokens), KV/FLOP projector, NumPy/PyTorch `HORIZON` transform, and deterministic `LOCK-4M` fixture generator.
- [`horizon_vllm_patch.py`](horizon_vllm_patch.py) — Runtime `Gemma4RotaryEmbedding` query-only patch for `vLLM` (global `head_size == 512` layers only, bit-exact identity for `p + 1 <= L0`).
- [`verify_llm_bet.py`](verify_llm_bet.py) — Offline deterministic verifier (`preflight`, `selftest`, `audit`).
- [`run_quadrillion_llm.py`](run_quadrillion_llm.py) — Turnkey Quadrillion / Qualia runner with Gate `G0`/`K1`/`K2`/`K3`, GPU watchdog (`--max-gpu-seconds 49500`), and SubQ `$12` hard cap (dry-run default).
- [`qualia_graph.json`](qualia_graph.json) — 9-node Quadrillion Qualia experiment DAG.
- [`colab_e4b_rehearsal.ipynb`](colab_e4b_rehearsal.ipynb) — 1-click Colab dress rehearsal for `google/gemma-4-E4B-it` (`128K → 1M`, `~20 min`, 0 Quadrillion GPU hours).
- [`tests/test_lock4m.py`](tests/test_lock4m.py) — Local CPU test suite covering math, bit-exact identity, `vLLM` hook behavior, adversarial tampering, and SubQ budget guards.

---

## Quick Start

### 1. Local Offline Self-Test (CPU, Zero Spend)

```bash
python3 verify_llm_bet.py preflight
python3 verify_llm_bet.py selftest
pytest -q
```

### 2. Free Dress Rehearsal on Google Colab (`E4B`, `128K → 1M`, `~20 min`)

Open directly in Colab:
`https://colab.research.google.com/github/carson-olaf/gemma4-188-token-horizon/blob/main/colab_e4b_rehearsal.ipynb`

### 3. Quadrillion / Qualia Production Run (`1× B200 192 GB` preferred; fallback `1× H200 141 GB`)

Estimated budget: **4–6 GPU-h on B200** (or **8–10 GPU-h on H200**, hard cap `14.0 h`, early abort `≤ 1.7 h`) + **`~$7.80`** SubQ Savant 1.4 comparator (hard cap `$12.00`).

```bash
python3 run_quadrillion_llm.py preflight --out artifacts/g0_preflight.json
python3 run_quadrillion_llm.py gen-fixtures --prereg prereg.json --split cal  --corpus pg19 --write-text --out-dir artifacts/fixtures --lengths 131072 1048576
python3 run_quadrillion_llm.py gen-fixtures --prereg prereg.json --split test --corpus pg19 --write-text --out-dir artifacts/fixtures

python3 run_quadrillion_llm.py calibrate --prereg prereg.json --cal-manifest artifacts/fixtures/fixtures_cal_1048576.json --engine vllm --out artifacts/alpha.json
python3 run_quadrillion_llm.py gate --id K3 --prereg prereg.json --alpha-lock artifacts/alpha.json

for L in 131072 1048576 2097152; do
  python3 run_quadrillion_llm.py eval --prereg prereg.json --manifest artifacts/fixtures/fixtures_test_${L}.json --cond B0 --engine vllm --out artifacts/runs/B0_${L}.jsonl
  python3 run_quadrillion_llm.py eval --prereg prereg.json --manifest artifacts/fixtures/fixtures_test_${L}.json --cond T  --alpha-lock artifacts/alpha.json --engine vllm --out artifacts/runs/T_${L}.jsonl
done
python3 run_quadrillion_llm.py eval --prereg prereg.json --manifest artifacts/fixtures/fixtures_test_3932160.json --cond T --alpha-lock artifacts/alpha.json --engine vllm --write-identity artifacts/identity.npz --out artifacts/runs/T_3932160.jsonl

SUBQ_API_KEY="$SUBQ_API_KEY" python3 run_quadrillion_llm.py subq \
  --prereg prereg.json \
  --manifests artifacts/fixtures/fixtures_test_131072.json artifacts/fixtures/fixtures_test_1048576.json artifacts/fixtures/fixtures_test_3932160.json \
  --engine live --execute-subq --max-usd 12.0 --out artifacts/runs/subq.jsonl

python3 verify_llm_bet.py audit \
  --prereg prereg.json \
  --fixtures artifacts/fixtures/fixtures_test_*.json \
  --runs artifacts/runs \
  --identity artifacts/identity.npz \
  --alpha-lock artifacts/alpha.json \
  --out artifacts/report.json
```
