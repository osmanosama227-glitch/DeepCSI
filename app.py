"""DeepCSI Gradio demo (Hugging Face Space).

Same trained models, synthetic data and metrics as the FastAPI + Streamlit
version in the GitHub repo; only the interface layer differs because Docker
Spaces are paid-only on free Hugging Face accounts.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

try:
    import spaces  # Hugging Face ZeroGPU; absent locally
except ImportError:  # local run: no-op decorator
    class spaces:  # noqa: N801
        @staticmethod
        def GPU(fn=None, **_kwargs):
            return fn if fn is not None else (lambda f: f)

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.csi_autoencoder import CSIAutoencoder
from utils.metrics import beamforming_gain_numpy, beamforming_loss_db, nmse_db

DEVICE = torch.device("cpu")

# --- data: regenerate deterministically (seed 42) if not shipped -----------
TEST_PATH = ROOT / "data" / "processed" / "test.npy"
NORM_PATH = ROOT / "data" / "processed" / "norm_params.json"
if not TEST_PATH.exists():
    subprocess.run(
        [sys.executable, str(ROOT / "data" / "generate_data.py")],
        check=True,
        cwd=ROOT,
    )
TEST_DATA = np.load(TEST_PATH)
NORM = json.loads(NORM_PATH.read_text()) if NORM_PATH.exists() else None

MODELS = {}
for cr in (4, 16, 32):
    path = ROOT / "models" / "weights" / f"deepcsi_cr{cr}.pt"
    model = CSIAutoencoder(compression_ratio=cr).to(DEVICE)
    checkpoint = torch.load(path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    MODELS[cr] = model


@spaces.GPU
def run_inference(sample_np: np.ndarray, cr: int):
    model = MODELS[cr]
    tensor = torch.from_numpy(sample_np.astype(np.float32)).unsqueeze(0)
    start = time.time()
    with torch.no_grad():
        recon, _latent = model(tensor)
    inference_ms = (time.time() - start) * 1000.0
    nmse = float(nmse_db(recon, tensor).item())
    recon_np = recon.squeeze(0).numpy()
    gain = float(beamforming_gain_numpy(recon_np, sample_np))
    return recon_np, inference_ms, nmse, gain, float(beamforming_loss_db(gain))


def heatmaps(original: np.ndarray, recon: np.ndarray):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5))
    panels = [
        (original[0], "Original — real"),
        (recon[0], "Reconstructed — real"),
        (np.abs(original[0] - recon[0]), "Absolute error — real"),
        (original[1], "Original — imaginary"),
        (recon[1], "Reconstructed — imaginary"),
        (np.abs(original[1] - recon[1]), "Absolute error — imaginary"),
    ]
    for ax, (data, title) in zip(axes.flat, panels):
        im = ax.imshow(data, cmap="viridis")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("delay tap")
        ax.set_ylabel("antenna")
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    return fig


def format_result(cr, inference_ms, nmse, gain, loss):
    latent = 2048 // cr
    saved = (1.0 - latent / 2048) * 100.0
    return (
        f"**Compression ratio:** CR{cr} — 2,048 → {latent} scalars "
        f"({saved:.2f}% scalar reduction)\n\n"
        f"**NMSE:** {nmse:.2f} dB\n\n"
        f"**MRT beamforming gain retained:** {gain * 100:.2f}% "
        f"(loss {loss:.2f} dB)\n\n"
        f"**Inference time:** {inference_ms:.2f} ms on CPU"
    )


def benchmark(sample_index, cr):
    cr = int(cr)
    index = int(sample_index)
    if index < 0 or index >= len(TEST_DATA):
        raise gr.Error(f"Sample index must be 0–{len(TEST_DATA) - 1}.")
    sample = TEST_DATA[index].astype(np.float32)
    recon, ms, nmse, gain, loss = run_inference(sample, cr)
    return format_result(cr, ms, nmse, gain, loss), heatmaps(sample, recon)


def upload(file, cr):
    cr = int(cr)
    if file is None:
        raise gr.Error("Upload a .npy file first.")
    path = Path(file)
    if path.stat().st_size > 1024 * 1024:
        raise gr.Error("File exceeds the 1 MiB limit.")
    try:
        arr = np.load(path, allow_pickle=False)
    except Exception as exc:
        raise gr.Error(f"Could not parse .npy file: {exc}")
    if arr.ndim == 3 and arr.shape == (2, 32, 32):
        raw = arr.astype(np.float32)
    elif arr.ndim == 2 and arr.shape == (32, 32) and np.iscomplexobj(arr):
        raw = np.stack([np.real(arr), np.imag(arr)], axis=0).astype(np.float32)
    else:
        raise gr.Error(
            f"Invalid shape {arr.shape}. Expected (2, 32, 32) float or (32, 32) complex."
        )
    if not np.all(np.isfinite(raw)):
        raise gr.Error("Uploaded tensor contains non-finite values.")
    already_normalized = bool(raw.min() >= 0.0 and raw.max() <= 1.0)
    if NORM is not None and not already_normalized:
        lo, hi = float(NORM["min"]), float(NORM["max"])
        sample = np.clip((raw - lo) / (hi - lo + 1e-10), 0.0, 1.0).astype(np.float32)
    else:
        sample = raw
    recon, ms, nmse, gain, loss = run_inference(sample, cr)
    return format_result(cr, ms, nmse, gain, loss), heatmaps(sample, recon)


RESULTS_MD = """
## Held-out synthetic test results (2,000 samples)

Retrained and re-evaluated from the repository (25 epochs per model, seed 42,
training-split-only normalization). Raw output: `results/metrics.csv` in the
[GitHub repo](https://github.com/osmanosama227-glitch/DeepCSI).

| CR | Retained scalars | Scalar reduction | DeepCSI NMSE | DeepCSI MRT gain | DCT NMSE | DCT MRT gain |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 512 | 75.00% | -38.44 dB | 99.98% | -49.52 dB | 100.00% |
| 16 | 128 | 93.75% | -38.36 dB | 99.98% | -42.52 dB | 99.99% |
| 32 | 64 | 96.88% | -38.00 dB | 99.98% | -40.92 dB | 99.99% |

Honest reading: **the 2D DCT baseline achieves lower (better) NMSE than
DeepCSI at every compression ratio on this synthetic dataset.** DeepCSI's
result is that a learned encoder/decoder retains almost all MRT beamforming
gain at the same scalar budgets.

## Scope and limitations

- Data are **synthetic, 3GPP-inspired** angular-delay CSI — not real
  Nokia/Orange network measurements. No COST2100 channel model is used.
- Implemented experiment: synthetic `(2, 32, 32)` angular-delay tensors
  (2,048 scalars). The 32 antennas × 256 subcarriers → 2D FFT → truncation
  pipeline is the conceptual target, not the evaluated data path.
- Scalar-reduction percentages are relative to the truncated 2,048-scalar
  representation; no latent quantization or entropy coding is implemented, so
  these are scalar counts, not transmitted bit counts.
- Single-cell, single-user MRT only; no mobility, channel-estimation error or
  feedback delay is modelled.
- Built by an 11-member team during the Orange × Nokia summer program.
  Individual team members' names are omitted.
- No license: all rights reserved.
"""

with gr.Blocks(title="DeepCSI — AI-Native CSI Compression") as demo:
    gr.Markdown(
        "# 📡 DeepCSI — AI-Native Massive MIMO CSI Compression\n"
        "**Orange × Nokia summer program prototype (11-member team)** · "
        "PyTorch CNN autoencoder · synthetic 3GPP-inspired data\n\n"
        "A CNN autoencoder compresses a `2 × 32 × 32` angular-delay CSI tensor "
        "(2,048 scalars) to 512, 128 or 64 latent scalars (CR4 / CR16 / CR32) "
        "and a residual decoder reconstructs it at the base-station side. "
        "Code: [github.com/osmanosama227-glitch/DeepCSI]"
        "(https://github.com/osmanosama227-glitch/DeepCSI)"
    )
    with gr.Tab("Benchmark sample"):
        with gr.Row():
            sample_index = gr.Slider(
                0, len(TEST_DATA) - 1, value=42, step=1,
                label=f"Test sample index (0–{len(TEST_DATA) - 1})",
            )
            cr_bench = gr.Radio([4, 16, 32], value=16, label="Compression ratio")
        run_bench = gr.Button("Run inference", variant="primary")
        bench_text = gr.Markdown()
        bench_plot = gr.Plot(label="Original vs reconstructed CSI")
        run_bench.click(
            benchmark, [sample_index, cr_bench], [bench_text, bench_plot]
        )
    with gr.Tab("Upload your CSI"):
        gr.Markdown(
            "Upload a `.npy` file with shape `(2, 32, 32)` float "
            "(real/imaginary channels) or `(32, 32)` complex. "
            "A sample file, `data/sample_external_channel.npy`, is in the repo."
        )
        with gr.Row():
            upload_file = gr.File(label=".npy file", file_types=[".npy"])
            cr_upload = gr.Radio([4, 16, 32], value=16, label="Compression ratio")
        run_upload = gr.Button("Run inference", variant="primary")
        upload_text = gr.Markdown()
        upload_plot = gr.Plot(label="Original vs reconstructed CSI")
        run_upload.click(
            upload, [upload_file, cr_upload], [upload_text, upload_plot]
        )
    with gr.Tab("Results & limitations"):
        gr.Markdown(RESULTS_MD)

if __name__ == "__main__":
    demo.launch()
