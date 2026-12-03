# How old am I? (DeepFace)

A privacy-first Streamlit web app that estimates a person's age from a photo and
computes a heuristic "Look Score". It detects faces with InsightFace, falls back to
a multi-backend DeepFace loop, and keeps all images in memory only.

## Highlights

- Three input methods: take a selfie, upload an image, or paste from the clipboard.
- Dual-model strategy: InsightFace `buffalo_sc` first, six DeepFace detector backends as fallback.
- Multi-face support: every detected person gets a cropped face, an age guess, and a Look Score.
- Privacy by design: no database, no disk writes, no third-party AI API calls.
- Mobile-friendly, centered layout served over HTTPS from a public Codespaces port.
- Zero persistent infrastructure: the whole app is a single `app.py` file.

## Documentation Index

- [Setup](./docs/setup.md) — prerequisites, installation, configuration, tests, and troubleshooting.
- [Architecture](./docs/architecture.md) — tech stack, system design, analysis pipeline, repository layout, advantages and limitations, CV blurb.
- [Features](./docs/features.md) — input methods, face detection strategy, Look Score formula, session state, and privacy behavior.
- [User Guide](./docs/user-guide.md) — step-by-step usage on desktop and mobile, reading results, and FAQs.

## Quick Start

```bash
git clone https://github.com/rexcclui/DeepFace.git && cd DeepFace
sudo xargs apt install -y < packages.txt
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501. The recommended path is GitHub Codespaces, which
installs everything and starts the server automatically. See
[docs/setup.md](./docs/setup.md) for details.

## How It Works

1. The photo is decoded, converted to RGB, and downscaled to at most 1000×1000.
2. InsightFace detects faces and estimates ages; DeepFace adds emotion per face.
3. If InsightFace finds nothing, DeepFace tries six detector backends in order.
4. Results are shown left to right and cleared with **Hard Reset App**.

## Tech Snapshot

| Area | Technology |
|---|---|
| Language / runtime | Python 3.11 on Debian Bookworm Dev Container |
| UI | Streamlit, streamlit-paste-button |
| Primary face analysis | InsightFace `buffalo_sc` via ONNX Runtime (CPU) |
| Fallback face analysis | DeepFace with TensorFlow CPU 2.13.1 and OpenCV |
| Hosting | GitHub Codespaces, public port 8501 |

## Repository Layout

```text
DeepFace/
├── app.py               # Entire app: UI + analysis logic
├── requirements.txt     # Python dependencies
├── packages.txt         # System (apt) dependencies
├── .streamlit/          # Streamlit server and UI settings
├── .devcontainer/       # Codespaces / Dev Container definition
└── docs/                # setup, architecture, features, user guide
```

## Known Limitations

- Results live only in the browser session; nothing is stored.
- CPU-only inference: group photos can take 15–45 seconds.
- Age estimates carry dataset bias and may be off by 5–15 years for some groups.
- The Look Score is an invented heuristic, not an objective measure.
- There is no automated test suite.

See [Architecture](./docs/architecture.md#limitations) for the full list.

## Contributing

There is no `CONTRIBUTING.md` yet. Open an issue or pull request on the repository
and describe the change and how you tested it manually.

## License

No license file is currently included in this repository. Contact the repository
owner before reusing the code.
