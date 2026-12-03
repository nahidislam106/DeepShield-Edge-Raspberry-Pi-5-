#!/usr/bin/env bash
# Full-screen browser on the Pi's own display. Waits for the scanner, then opens it.
URL="http://localhost:${PORT:-8000}"
for _ in $(seq 1 60); do curl -sf "$URL/api/health" >/dev/null && break; sleep 1; done
BROWSER=$(command -v chromium-browser || command -v chromium)
exec "$BROWSER" --kiosk --noerrdialogs --disable-infobars --no-first-run \
  --disable-session-crashed-bubble --overscroll-history-navigation=0 "$URL"
