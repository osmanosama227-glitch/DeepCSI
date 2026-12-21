# DeepCSI deployment

GitHub Pages cannot run this demo (PyTorch + FastAPI + Streamlit). Publish the
code on GitHub, deploy the demo on a Python host (for example Hugging Face
Spaces, Streamlit Community Cloud plus a separate API host, Render, or any
Docker host), and link the demo from the README.

## Artifacts the demo needs

The backend loads, relative to the repo root (override with `DATA_DIR` /
`WEIGHTS_DIR`):

- `models/weights/deepcsi_cr4.pt`, `deepcsi_cr16.pt`, `deepcsi_cr32.pt`
- `data/processed/test.npy`
- `data/processed/norm_params.json`
- `results/metrics.csv` (frontend benchmark tab)

Weights and results are committed to the repository. Processed data is
gitignored: regenerate it with `python data/generate_data.py` (seed 42), or
ship `test.npy` + `norm_params.json` with the deployment package.

## Environment variables

Backend:

- `DEEPCSI_CORS_ORIGINS` — comma-separated allowed frontend origins.
  Default: `http://localhost:8501,http://127.0.0.1:8501`.
  In production set this to the exact demo origin, not `*`.
- `DEEPCSI_MAX_UPLOAD_BYTES` — `.npy` upload cap. Default: `1048576`.
- `DATA_DIR`, `WEIGHTS_DIR` — artifact locations if not repo-relative.

Frontend:

- `DEEPCSI_BACKEND_URL` — backend base URL. Default: `http://localhost:8000`.

## Local run

```bash
uvicorn backend.app:app --port 8000
streamlit run frontend/app.py        # http://localhost:8501
```

Check `GET http://localhost:8000/health`: `status` must be `"ok"` and
`ready_for_inference` true before calling the demo live. If weights or test
data are missing it reports `"degraded"` and the frontend hides inference
metrics instead of showing placeholder numbers.

## Docker

```bash
docker compose up --build
```

- Backend: `http://localhost:8000/health`
- Frontend: `http://localhost:8501`

The compose file mounts `models/weights`, `data/processed`, and `results`
read-only into both services, so retrained artifacts are picked up without
rebuilding the image. Stop with `docker compose down`.

## Before exposing publicly

- Set `DEEPCSI_CORS_ORIGINS` to the real frontend origin.
- Put the API behind HTTPS (host-provided) and consider rate limiting at the
  host/reverse-proxy level; the app itself only caps upload size.
- Confirm the health endpoint reports `"ok"` on the deployed URL and run one
  benchmark prediction end to end before linking the demo from a CV.
