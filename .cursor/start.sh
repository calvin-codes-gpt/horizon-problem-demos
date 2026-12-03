#!/usr/bin/env bash
# Serves the static demo site. Safe to run again: if the port is open, exit.
set -euo pipefail
cd "$(dirname "$0")/.."

PORT=4173
if python3 - "$PORT" << 'PY'
import socket, sys
port = int(sys.argv[1])
s = socket.socket()
s.settimeout(0.3)
try:
    s.connect(("127.0.0.1", port))
except OSError:
    raise SystemExit(1)
finally:
    s.close()
PY
then
  echo "demo site already listening on ${PORT}"
  exit 0
fi

exec python3 -m http.server "$PORT" --bind 0.0.0.0
