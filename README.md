# DeepCSI — AI-Native Massive MIMO CSI Compression

> **Context:** Orange × Nokia summer program prototype (11-member team)
> **Stack:** Python, PyTorch, FastAPI, Streamlit, Plotly, NumPy, SciPy
> **Data:** synthetic, 3GPP-inspired angular-delay CSI — **not** real Nokia/Orange network measurements
> **Live demo:** https://osman2005-deepcsi.hf.space (Gradio interface in `app.py`, same models/metrics)

DeepCSI is a research prototype for compressing Channel State Information (CSI)
feedback in FDD massive MIMO. A CNN autoencoder compresses a `2 × 32 × 32`
angular-delay CSI tensor (2,048 real scalars) into a latent vector of 512, 128,
or 64 scalars (compression ratios CR4, CR16, CR32), and a residual decoder
reconstructs it at the base-station side. Reconstruction quality is reported as
NMSE and as downstream MRT beamforming-gain retention, benchmarked against a
2D DCT baseline at the same scalar budgets.

## Scope: what is implemented vs conceptual

- **Implemented and evaluated here:** synthetic sparse angular-delay tensors of
  shape `(2, 32, 32)`, generated directly in the angular-delay domain by
  `data/generate_data.py` (seed 42; 7,000 train / 1,000 validation / 2,000 test).
  Normalization statistics are computed from the **training split only**.
- **Conceptual target pipeline:** in a deployed FDD system, spatial-frequency
  CSI (for example 32 antennas × 256 subcarriers) would first be transformed to
  the angular-delay domain (2D FFT) and delay-truncated to `32 × 32` before the
  encoder. FFT/truncation utilities are included in `utils/transforms.py`, but
  the evaluated dataset does not come from measured or simulated 32×256
  spatial-frequency channels, and no COST2100 channel model is used in this repo.
- Scalar-reduction percentages below are relative to the truncated
  angular-delay representation (2,048 scalars), not to raw 32×256 CSI
  (16,384 float32 scalars). Latent values are float32 scalars; no quantization
  or entropy coding of the latent vector is implemented, so these are scalar
  counts, not transmitted bit counts.

## Results (held-out synthetic test set, 2,000 samples)

Retrained and re-evaluated from this repository (25 epochs per model, seed 42,
training-split-only normalization). Raw output: `results/metrics.csv`.

| CR | Retained scalars | Scalar reduction | DeepCSI NMSE | DeepCSI MRT gain | DCT NMSE | DCT MRT gain |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 512 | 75.00% | -38.44 dB | 99.98% | -49.52 dB | 100.00% |
| 16 | 128 | 93.75% | -38.36 dB | 99.98% | -42.52 dB | 99.99% |
| 32 | 64 | 96.88% | -38.00 dB | 99.98% | -40.92 dB | 99.99% |

Honest reading: **the 2D DCT baseline achieves lower (better) NMSE than
DeepCSI at every compression ratio on this synthetic dataset.** DeepCSI's
result is that a learned encoder/decoder retains almost all MRT beamforming
gain at these scalar budgets; it does not beat the classical baseline on
reconstruction error here. Any future claim of superiority would need a
harder/more realistic channel model, quantization-aware bit accounting, and
comparison at equal transmitted bits.

## Repository structure

```text
DeepCSI/
├── README.md
├── DEPLOYMENT.md            (how to run/deploy the demo honestly)
├── FIXES_APPLIED.md         (pre-publication fixes vs the original zip)
├── requirements.txt
├── Dockerfile / docker-compose.yml
├── preflight.py             (end-to-end sanity check)
├── data/
│   ├── generate_data.py     (synthetic dataset, train-only normalization)
│   └── sample_external_channel.npy
├── models/
│   ├── csi_autoencoder.py   (CNN encoder + residual decoder)
│   ├── dct_baseline.py      (2D DCT comparison)
│   ├── train.py
│   └── evaluate.py          (writes results/metrics.csv + figures)
├── backend/
│   ├── app.py               (FastAPI inference API)
│   └── test_backend.py
├── frontend/
│   └── app.py               (single canonical Streamlit demo)
├── utils/                   (FFT/truncation, metrics, seeding)
└── tests/
```

Trained weights (`models/weights/*.pt`) and evaluation results (`results/`,
including `metrics.csv` and figures) are committed so the reported numbers can
be checked from a clone. Processed data (`data/processed/`) is gitignored and
regenerates deterministically with `python data/generate_data.py` (seed 42);
the deployment package additionally includes `data/processed/test.npy` and
`norm_params.json` so the demo runs without regenerating.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python data/generate_data.py
python models/train.py --compression-ratio 4  --epochs 25
python models/train.py --compression-ratio 16 --epochs 25
python models/train.py --compression-ratio 32 --epochs 25
python models/evaluate.py
python preflight.py
```

Run the demo locally (two terminals):

```bash
uvicorn backend.app:app --port 8000
streamlit run frontend/app.py
```

Then open the Streamlit URL it prints (default `http://localhost:8501`).
The frontend reads the backend address from `DEEPCSI_BACKEND_URL`
(default `http://localhost:8000`). If the backend or weights are unavailable,
the UI shows metrics as unavailable — it never displays placeholder numbers.

## API

- `GET /health` — `status: "ok"` only when a model and test data are loaded;
  otherwise `"degraded"` with `ready_for_inference: false`.
- `GET /sample/{index}` — one benchmark test tensor.
- `POST /predict` — benchmark index or explicit 32×32 real/imag matrices.
- `POST /predict/upload` — `.npy` upload, `(2, 32, 32)` float or `(32, 32)`
  complex; size-limited by `DEEPCSI_MAX_UPLOAD_BYTES` (default 1 MiB).

CORS origins are restricted via `DEEPCSI_CORS_ORIGINS` (comma-separated;
defaults to the local Streamlit origin). See `DEPLOYMENT.md` before exposing
the API publicly.

## Limitations

- Synthetic 3GPP-inspired data only; no real channel measurements, mobility,
  noise/estimation error at the UE, or feedback delay are modeled.
- No latent quantization/entropy coding: scalar reduction is not bit reduction.
- DCT baseline is stronger on NMSE for this dataset (see Results).
- Single-cell, single-user MRT gain only; no multi-user precoding evaluation.

## Team

Built by an 11-member team during the Orange × Nokia summer program.
Individual team members' names are omitted from this public repository.

## License

No license is included yet. Public visibility of this repository does not by
itself grant reuse rights; a license will be added only with program/team
agreement.
