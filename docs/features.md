# Features

[← Back to README](../README.md) · [Setup](./setup.md) · [Architecture](./architecture.md) · [User Guide](./user-guide.md)

## Input methods

| Tab | Component | Behavior |
|---|---|---|
| 📸 Take a Selfie | `st.camera_input` | Analyzes automatically after the photo is taken |
| 📁 Upload Image | `st.file_uploader` (`jpg`, `jpeg`, `png`) | Shows an "Analyze Uploaded Photo! 🚀" button; analysis runs on click |
| 📋 Paste Image | `streamlit-paste-button` | Analyzes automatically after pasting. Includes iPhone/iPad and Android copy instructions so mobile users can share photos without browsing |

If `streamlit-paste-button` is not installed, the Paste tab shows a warning instead of failing.

## Image preprocessing

Every image is opened with PIL, converted to RGB, and downscaled with `thumbnail((1000, 1000), LANCZOS)` for memory safety. The processed image is shown with the caption "Image received!".

## Face detection and age estimation

1. **Primary — InsightFace `buffalo_sc`** (CPU, ONNX, `det_size=(640, 640)`). Returns bounding box, age, and detection score for every face. It has better demographic accuracy, especially for young and Asian faces. The model is cached with `st.cache_resource`.
2. **Emotion on the primary path** — DeepFace `emotion` on each padded face crop (`opencv` detector, `enforce_detection=False`). Emotion errors are ignored and treated as no emotion.
3. **Fallback — DeepFace multi-backend loop**, used when InsightFace is unavailable or finds no faces. Backends are tried in this order: `retinaface`, `mtcnn`, `fastmtcnn`, `yunet`, `opencv`, `ssd`. The result with the most faces is kept; the loop exits early once 2 or more faces are found. Each call uses `actions=['age','emotion']`, `enforce_detection=True`, `align=False`.

Faces are sorted left to right (InsightFace by `bbox[0]`, DeepFace by `region['x']`). Ages from InsightFace are rounded and floored at 1.

## Look Score

```
Look Score = min(10.0, face_confidence × 7 + positive_emotion × 3), rounded to 1 decimal
```

| Term | Range | Weight | Source |
|---|---|---|---|
| `face_confidence` | 0.0–1.0 | 70% | Detector confidence (InsightFace `det_score`, or DeepFace `face_confidence`, default `0.5`) |
| `positive_emotion` | 0.0–1.0 | 30% | `(happy% + surprise%) / 100` |

The Look Score is an invented heuristic that blends detection quality and expression. It is not an aesthetic or clinical standard.

## Results display

- Heading "Found N person(s)".
- One bordered card per person: a face crop (25 px padding, clamped to image bounds) and two metrics, **Age Guess** (`X yrs`) and **Look Score** (`Y / 10`).
- A balloon animation plays once per successful analysis.
- If a crop is empty, a 📷 placeholder is shown.

## Session state

| Key | Type | Content |
|---|---|---|
| `analysis_results` | `list[dict] \| None` | `[{age: int, look_score: float}, …]` |
| `face_crops` | `list[np.ndarray \| None]` | Cropped face regions |
| `show_balloons` | `bool` | One-shot flag for the celebration animation |

Results survive Streamlit reruns (switching tabs, sidebar actions). Starting a new analysis clears stale results first.

## Sidebar

- **Hard Reset App** clears all three state keys, runs `gc.collect()`, and reruns.
- Caption: "Powered by DeepFace AI".

## Privacy and data handling

- Photos are processed in memory only. They are never written to disk, sent to a third-party API, or persisted past the browser session.
- After analysis the image array is deleted and `gc.collect()` is called.
- There is no database, authentication, or user accounts.

## UI styling

Custom CSS hides the Streamlit menu, footer and header, and styles metric cards (dark blue with white text) and full-width rounded buttons. The layout is centered for mobile friendliness.

## Error handling

| Situation | Message |
|---|---|
| No face found by any fallback backend | Warning: "No face detected. Try facing the camera directly with good lighting." |
| Other backend failure | Error: "The AI is having a moment. Please try a clearer photo or a different angle." plus an "Error details" expander |
| Missing paste component | Warning with the `pip install streamlit-paste-button` instruction |
