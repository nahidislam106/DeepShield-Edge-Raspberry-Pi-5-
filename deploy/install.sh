#!/usr/bin/env bash
# One-time setup on Raspberry Pi OS (Bookworm, 64-bit). Run from the project folder:
#   bash deploy/install.sh            # install only
#   bash deploy/install.sh --service  # also start on boot
#   bash deploy/install.sh --kiosk    # also open full-screen on the Pi's display at login
set -euo pipefail
cd "$(dirname "$0")/.."
APP_DIR="$(pwd)"

echo "==> System packages (camera stack + OpenCV)"
sudo apt-get update
sudo apt-get install -y python3-venv python3-picamera2 python3-opencv python3-numpy libatlas-base-dev 2>/dev/null \
  || sudo apt-get install -y python3-venv python3-picamera2 python3-opencv python3-numpy

echo "==> Python environment (uses the apt picamera2 and OpenCV)"
python3 -m venv --system-site-packages .venv
. .venv/bin/activate
pip install --upgrade pip
grep -v opencv requirements.txt > /tmp/ds-req.txt
pip install -r /tmp/ds-req.txt
[ -f .env ] || cp .env.example .env

if [[ " $* " == *" --service "* || " $* " == *" --kiosk "* ]]; then
  echo "==> systemd service"
  sed "s|__APP_DIR__|$APP_DIR|g; s|__USER__|$USER|g" deploy/deepshield.service | sudo tee /etc/systemd/system/deepshield.service >/dev/null
  sudo systemctl daemon-reload
  sudo systemctl enable --now deepshield
fi

if [[ " $* " == *" --kiosk "* ]]; then
  echo "==> Kiosk autostart"
  mkdir -p "$HOME/.config/autostart"
  sed "s|__APP_DIR__|$APP_DIR|g" deploy/deepshield-kiosk.desktop > "$HOME/.config/autostart/deepshield-kiosk.desktop"
  chmod +x deploy/kiosk.sh
fi

echo
echo "Done. Start it with ./run.sh and open http://$(hostname -I | awk '{print $1}'):8000"
