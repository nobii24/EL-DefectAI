#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

PYTHON_BIN="${PYTHON_BIN:-python3}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python was not found. Install Python 3.10+ first."
  exit 1
fi

"$PYTHON_BIN" -m venv venv
. venv/bin/activate

python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt

echo
echo "Setup complete."
echo "Run the app with:"
echo "  ./venv/bin/python server.py"
echo
echo "Then open:"
echo "  http://127.0.0.1:5000"
