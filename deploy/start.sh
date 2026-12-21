#!/bin/sh
# Single-container demo: FastAPI backend on 8000, Streamlit frontend on $PORT.
set -e
export DEEPCSI_BACKEND_URL="${DEEPCSI_BACKEND_URL:-http://127.0.0.1:8000}"
export DEEPCSI_CORS_ORIGINS="${DEEPCSI_CORS_ORIGINS:-http://localhost:8501,http://127.0.0.1:8501}"
if [ ! -f data/processed/test.npy ]; then
  echo "Generating synthetic dataset (seed 42)..."
  python data/generate_data.py
fi
uvicorn backend.app:app --host 127.0.0.1 --port 8000 &
exec streamlit run frontend/app.py --server.address 0.0.0.0 --server.port "${PORT:-7860}" --server.headless true
