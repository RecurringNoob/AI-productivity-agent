# Screenshot tool

Regenerates every image in `docs/images` from the real software, offline. See the docstring in
`make_screenshots.py` for exactly what is captured and what is only presentation.

```bash
cd tools/screenshots && npm install && cd ../..    # Swagger UI bundle + fonts (not committed)
pip install playwright pillow && playwright install chromium
make screenshots
```

Run it again after changing the demo output, the API docs, or the UI copy. The images are
timestamped by whenever they were generated (the demo server uses today's date).
