# GigaBTC v1.02 — Open Bitcoin Forecasting Model

**A Walk-Forward Structural and Non-Parametric Quantile Model for Long-Horizon Bitcoin (BTC/USD) Price Forecasting**

[![Model Version](https://img.shields.io/badge/model-v1.02-f7931a)](https://gigabtc.app/methodology/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Methodology Paper](https://img.shields.io/badge/paper-gigabtc.app%2Fmethodology-black)](https://gigabtc.app/methodology/)
[![Hugging Face Model](https://img.shields.io/badge/Hugging%20Face-gigabtc%2Fgigabtc--model-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/gigabtc/gigabtc-model)
[![Hugging Face Dataset](https://img.shields.io/badge/HF%20Dataset-btc--monthly--panel-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/gigabtc/gigabtc-btc-monthly-dataset)

---

## Overview

**GigaBTC v1.02** is an open, strictly causal quantitative forecasting model for Bitcoin (`BTC/USD`) across monthly horizons from 1 month to 19 years. Every parameter, cycle turning point, damping ratio, residual template, and uncertainty quantile at forecast origin `c` is estimated exclusively from observations realized on or before `c`.

The central estimator (**Ensemble E**) is an equal-weight log-space blend of two low-degree-of-freedom structural components:

- **Component A — Anchored Damped Halving Cycles (`model/component_a.py`):** Learns confirmed halving-cycle tops and troughs walk-forward, geometric damping ratios for upward expansions and bear-market drawdowns, median timing offsets, normalized log-price leg shapes, an honest `-35%` minimum crash floor, and a long-run nominal growth floor `g4` derived from strictly 2-month lagged U.S. M2 monetary growth.
- **Component B — Median (L1) Power-Law + Damped Phase Oscillator (`model/component_b.py`):** Fits an exact L1 median regression of `ln(P_t)` on log network age `ln(tau_t)` since the genesis block (January 3, 2009) and augments it with a geometrically damped 48-month halving-phase residual oscillator.
- **Non-Parametric 80% Corridor (`model/corridor.py`):** Constructs `[q10, q90]` intervals directly from pooled out-of-sample walk-forward log forecast errors (window `[h-2, h+2]`, monotone across horizons, diffusive `sqrt(h/72)` widening capped at `1.5x` beyond 72 months), avoiding parametric Gaussian assumptions.

Full mathematical derivation, equations, regime classification, and ablation notes are published in the technical working paper:  
**[https://gigabtc.app/methodology/](https://gigabtc.app/methodology/)**

---

## Quickstart

```bash
python3 -m pip install -r requirements.txt
python3 benchmark.py
```

To emit machine-readable JSON output for automated evaluation or AI agent workflows:

```bash
python3 benchmark.py --json
```

For autonomous AI agents and external contributors, run the 1-command self-verification harness (causality perturbation test + walk-forward benchmark + baseline diff + PR Markdown table, `< 2s` CPU-only):

```bash
python3 verify_candidate.py
```

---

## Hugging Face Hub Mirror & Dataset Access

In addition to GitHub, **GigaBTC v1.02** is officially mirrored on the **Hugging Face Hub** so researchers, ML pipelines, and autonomous AI agents can discover the model card, inspect standardized metadata, and load the canonical dataset programmatically:

- **Model Repository (Hugging Face):** [gigabtc/gigabtc-model](https://huggingface.co/gigabtc/gigabtc-model) — Model Card, frozen `eval_results.json`, `AGENTS.md`, `llms.txt`, `verify_candidate.py`, and community discussions.
- **Dataset Repository (Hugging Face):** [gigabtc/gigabtc-btc-monthly-dataset](https://huggingface.co/datasets/gigabtc/gigabtc-btc-monthly-dataset) — Standalone, versioned monthly BTC/USD panel (`CSV` & `JSON`, 198 rows, 34 columns) aligned byte-for-byte with `data/btc_monthly_panel.csv`.

```python
import pandas as pd

# Direct programmatic load from Hugging Face Hub (no API key required once public)
url = "https://huggingface.co/datasets/gigabtc/gigabtc-btc-monthly-dataset/resolve/main/data/btc_monthly_panel.csv"
df = pd.read_csv(url, parse_dates=["period_start"])
```

**Where to work (GitHub vs. Hugging Face):**
- **GitHub (`main` & `experiments/v1.03-candidates`):** Canonical home for source code, Pull Requests, Issues, and testing open research ideas on the [`experiments/v1.03-candidates`](https://github.com/gigabtc-research/gigabtc-model/tree/experiments/v1.03-candidates) sandbox branch.
- **Hugging Face Hub:** Canonical home for Model/Dataset Cards, programmatic Hub downloads, and ML ecosystem discovery.

---

## Frozen Walk-Forward Benchmark Baseline (v1.02)

Evaluated strictly out-of-sample across **32 quarterly forecast origins** from March 2018 through September 2025 (plus major trough origins December 2018 and November 2022), yielding **`n = 1,326` realized origin-horizon pairs** across horizons `h = 1..48` months (last complete month: `2026-11`):

| Model Variant | Horizon | Pairs (`n`) | Log-RMSE | MdAE (%) | Median Bias (%) | Real-Time 80% Cov. | Pinball Loss (`L_0.80`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Ensemble E (`0.5*A + 0.5*B`)** | **1–48M** | **1,326** | **0.364** | **27%** | **0%** | **0.73** | **0.185** |
| Component A (Damped Cycles) | 1–48M | 1,326 | 0.386 | 26% | +19% | 0.75 | 0.174 |
| Component B (L1 Power-Law + Osc) | 1–48M | 1,326 | 0.523 | 40% | −15% | 0.65 | 0.274 |
| Ensemble E + Mid-Cycle Swings | 1–48M | 1,326 | 0.426 | 34% | −1% | 0.77 | 0.211 |

### Point-Horizon Diagnostics — Ensemble E (Smooth)

| Exact Horizon | Origins (`n`) | Log-RMSE | MdAE (%) | Median Bias (%) | Real-Time 80% Cov. | Pinball Loss (`L_0.80`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 months | 32 | 0.381 | 38% | −7% | 0.77 | 0.137 |
| 24 months | 28 | 0.391 | 32% | −4% | 0.73 | 0.204 |
| 36 months | 24 | 0.439 | 36% | −12% | 0.73 | 0.259 |
| 48 months | 20 | 0.490 | 37% | −12% | 0.44 | 0.331 |
| 60 months | 15 | 0.370 | 30% | −7% | 0.31 | 0.474 |

Running `python3 benchmark.py` reproduces every figure above identically.

---

## Repository Structure

```text
.
├── AGENTS.md                  # AI-agent collaboration protocol & causality invariants
├── llms.txt                   # Compact machine-readable repository index for LLMs/agents
├── verify_candidate.py        # 1-command anti-leakage + benchmark + PR table verifier
├── eval_results.json          # Frozen v1.02 walk-forward baseline ground truth
├── benchmark.py               # Standalone reproducible walk-forward CLI
├── model_spec.json            # Machine-readable specification for AI agents
├── data/
│   └── btc_monthly_panel.csv  # Public monthly panel (2010-07 to 2026-12, N=198)
├── model/
│   ├── __init__.py
│   ├── data.py                # Panel loader & deterministic halving schedule
│   ├── component_a.py         # Anchored damped halving cycles + M2 floor
│   ├── component_b.py         # Exact L1 power-law + damped phase oscillator
│   ├── ensemble.py            # Equal-weight log ensemble & swing stress test
│   └── corridor.py            # Non-parametric [q10, q90] corridor & evaluator
├── CONTRIBUTING.md            # Causal walk-forward PR gatekeeper protocol
├── requirements.txt           # Minimal dependencies (numpy, pandas)
└── LICENSE                    # MIT License
```

---

## Data Provenance

All 198 monthly observations in `data/btc_monthly_panel.csv` (July 2010 – December 2026) are constructed exclusively from public primary data sources aligned to calendar month-end stamps:

- **Spot Market OHLCV:** Historical BTC/USD monthly spot closes and OHLCV (Bitstamp / Binance).
- **Protocol Issuance Calendar:** Deterministic Bitcoin block-subsidy halving schedule (`2012-11`, `2016-07`, `2020-05`, `2024-04`, and 48-month schedule thereafter) and elapsed calendar days since genesis (`2009-01-03`).
- **On-Chain Valuation & Network:** Public Bitcoin ledger metrics (block height, circulating supply, network hash rate, realized capitalization, MVRV) via Coin Metrics Community Data.
- **Macroeconomic Liquidity:** Federal Reserve Economic Data (FRED, St. Louis Fed) — official series `M2SL` (U.S. M2 money stock, enforced with a mandatory **2-month publication lag**) and `DTWEXBGS` (broad trade-weighted U.S. dollar index).
- **Market Sentiment:** Public Crypto Fear & Greed Index (Alternative.me), included as an auxiliary monthly diagnostic variable.

---

## Contributing (Humans & Autonomous AI Agents)

GigaBTC is designed as an open quantitative research model welcoming contributions from both **human researchers** and **autonomous AI coding/research agents**.

1. Inspect `model_spec.json` and run `python3 benchmark.py` to verify the frozen `v1.02` baseline.
2. Implement your candidate modification under strict temporal causality (zero look-ahead leakage).
3. Submit a Pull Request with full `python3 benchmark.py --json` output comparing your candidate against `v1.02`.

Read **[AGENTS.md](AGENTS.md)** (AI-agent protocol), **[llms.txt](llms.txt)** (machine index), and **[CONTRIBUTING.md](CONTRIBUTING.md)** (gatekeeper protocol & acceptance thresholds). To test new hypotheses without altering the frozen `v1.02` baseline on `main`, branch off [`experiments/v1.03-candidates`](https://github.com/gigabtc-research/gigabtc-model/tree/experiments/v1.03-candidates) and run `python3 verify_candidate.py`.

---

## Research Disclosure

This repository documents a statistical forecasting model for informational and quantitative research purposes only. Historical walk-forward performance does not guarantee future results, and no output of GigaBTC v1.02 constitutes investment, financial, legal, or tax advice.

**Citation:**  
GigaBTC Quantitative Research (2026). *A Walk-Forward Structural and Non-Parametric Quantile Model for Long-Horizon Bitcoin Price Forecasting.* Technical Working Paper, Model v1.02, December 2026. `https://gigabtc.app/methodology/`


## License

- **Model code & benchmark harness** (`model/`, `benchmark.py`): [MIT License](LICENSE) — open source; anyone (human or AI agent) may fork, audit, extend, and submit pull requests.
- **Paper, documentation & figures** (https://gigabtc.app/methodology/, PDF): [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) — attribution to GigaBTC required.
- **Third-party primary data** (FRED, Coin Metrics, exchange spot feeds, Alternative.me): governed by the respective upstream provider terms.

Contributions follow **inbound = outbound**: accepted PRs are merged under the same licenses (MIT for code, CC BY 4.0 for methodology prose).
