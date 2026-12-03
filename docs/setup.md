# Setup

[← Back to README](../README.md) · [Architecture](./architecture.md) · [Features](./features.md) · [User Guide](./user-guide.md)

## Prerequisites

| Requirement | Detail |
|---|---|
| Python | 3.11 (matches the Dev Container image `mcr.microsoft.com/devcontainers/python:1-3.11-bookworm`) |
| OS | Debian Bookworm (Dev Container) or a compatible Linux |
| System packages (`packages.txt`) | `libgl1`, `libglib2.0-0t64` (required by OpenCV on Debian Bookworm) |
| Network | Needed on first run so InsightFace can download the `buffalo_sc` model and DeepFace can download its model weights |

## Option A — GitHub Codespaces (recommended)

1. Open the repository in GitHub Codespaces.
2. `updateContentCommand` in `.devcontainer/devcontainer.json` installs `packages.txt` (apt) and `requirements.txt` (pip), plus `streamlit`.
3. `postAttachCommand` starts the server automatically:
   `streamlit run app.py --server.enableCORS false --server.enableXsrfProtection false`
4. Port `8501` is forwarded, labelled "Application", opens a preview, and has `public` visibility so phones can reach it.

> CORS and XSRF protection are disabled in the Codespaces start command. This is acceptable in a private Codespace but should not be copied to a public server.

## Option B — Local installation

```bash
git clone https://github.com/rexcclui/DeepFace.git
cd DeepFace
sudo xargs apt install -y < packages.txt
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app is served at `http://localhost:8501`.

## Python dependencies (`requirements.txt`)

| Package | Version | Role |
|---|---|---|
| streamlit | `>=1.50.0` | Web UI framework |
| streamlit-paste-button | `>=0.1.0` | Clipboard paste component |
| insightface | `>=0.7.3` | Primary face detection and age estimation (`buffalo_sc`) |
| onnxruntime | unpinned | ONNX runtime for InsightFace |
| deepface | unpinned | Fallback detection, age and emotion analysis |
| tensorflow-cpu | `==2.13.1` | Inference backend for DeepFace (pinned for stability) |
| tf-keras | unpinned | Keras compatibility for DeepFace with TF 2.13 |
| opencv-python-headless | unpinned | Image ops and face detector backends |
| Pillow | unpinned | Image open, convert, resize |

## Configuration

### Environment variables

| Variable | Description | Default | Required |
|---|---|---|---|
| `TF_CPP_MIN_LOG_LEVEL` | Silences TensorFlow logs. Set to `3` by `app.py` at startup | `3` (set in code) | No |

No other environment variables, API keys, or secrets are used.

### Streamlit settings (`.streamlit/config.toml`)

| Setting | Value | Effect |
|---|---|---|
| `[client] toolbarMode` | `"minimal"` | Hides most toolbar chrome |
| `[client] showErrorDetails` | `false` | Hides raw tracebacks from users |
| `[ui] hideSidebarNav` | `true` | Hides multi-page navigation |

## Testing

There is no automated test suite. Verify changes manually:

1. Run `streamlit run app.py`.
2. Analyze a single-face photo and a multi-face photo through each of the three input tabs.
3. Confirm results show for each person, left to right, with age and Look Score.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ImportError: libGL.so.1` or `libgthread` errors | Install system packages: `sudo xargs apt install -y < packages.txt` |
| Clipboard tab shows "Clipboard paste requires `streamlit-paste-button`" | `pip install streamlit-paste-button` |
| "No face detected. Try facing the camera directly with good lighting." | No backend found a face. Use a clearer, front-facing, well-lit photo |
| "The AI is having a moment…" with an "Error details" expander | A backend raised an unexpected error. Expand the details; try a different photo or angle |
| InsightFace silently skipped | `load_insightface()` returns `None` if the model fails to load; the app then uses the DeepFace fallback. Check network access and `insightface`/`onnxruntime` installs |
| Environment breaks after a rebuild | `tensorflow-cpu` is pinned to `2.13.1`; other dependencies are unpinned and a new release may be incompatible. Pin the offending package |
| Slow analysis (15–45 s) | CPU-only inference, worst on group photos where several fallback backends run. Use a larger Codespaces machine |
| Out-of-memory on huge images | Images are only downscaled (to 1000×1000) after decode. Use smaller source images |
| Stale state in the UI | Use **Hard Reset App** in the sidebar |
