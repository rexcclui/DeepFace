# User Guide

[← Back to README](../README.md) · [Setup](./setup.md) · [Architecture](./architecture.md) · [Features](./features.md)

## Open the app

Start the server (see [Setup](./setup.md)) and open the forwarded URL. In GitHub Codespaces, port 8501 is public, so the same URL works on a phone.

## Analyze a photo

### Take a selfie
1. Open the **📸 Take a Selfie** tab.
2. Allow camera access and snap a photo.
3. Analysis starts automatically.

### Upload an image
1. Open the **📁 Upload Image** tab.
2. Choose a `.jpg`, `.jpeg`, or `.png` file. Tip: use the "Search" or "Recent" folder on your phone to find files faster.
3. Click **Analyze Uploaded Photo! 🚀**.

### Paste from the clipboard
1. Copy the photo first:
   - **iPhone/iPad:** Photos → long-press a photo → **Copy Photo**.
   - **Android:** open a photo in your gallery → **Share** → **Copy**.
2. Return to the **📋 Paste Image** tab and tap **📋 Paste Image from Clipboard**.
3. Analysis starts automatically.

## Read the results

Each detected person appears left to right as a card with:

- **Age Guess** — estimated age in years.
- **Look Score** — a 0–10 score combining face-detection confidence (70%) and a smile/surprise expression (30%). It is for fun and is not an objective measure of appearance.

## Reset

Open the sidebar and click **Hard Reset App** to clear results and free memory.

## Tips for best results

- Face the camera directly with good lighting.
- Use a clear, un-cropped photo; very large images are downscaled to 1000×1000.
- Expect 15–45 seconds on group photos on CPU-only hosting.

## FAQ

**Are my photos stored?** No. They are processed in memory and discarded; nothing is written to disk or sent to a third party.

**Why did I get "No face detected"?** None of the detectors found a face. Try a front-facing, well-lit photo.

**Why is my age estimate off?** All age models carry dataset bias; errors of 5–15 years are possible, especially for older adults and under-represented groups.

**Will my results still be there after a refresh?** No. Results live only in the browser session and are lost on refresh, closing the tab, or Codespace sleep.

**Why does the first analysis take longer?** Models are downloaded and loaded on first use, then cached.

**Can I share a photo directly from my phone's share sheet?** Not yet; use the paste tab instead (see Limitations in [Architecture](./architecture.md)).
