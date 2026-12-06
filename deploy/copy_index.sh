#!/usr/bin/env bash
# Copies this machine's Qdrant collections to the server's as snapshots, so
# the server serves the very index the evals measured, with nothing parsed
# or embedded again. Overwrites the server's collections of the same name.
# Run after deploy/ship.sh has the stack up. Asks for the server's sudo
# password once (its Qdrant key is in root's .env).
# Usage: DEPLOY_HOST=<server> deploy/copy_index.sh
set -euo pipefail
cd "$(dirname "$0")/.."
: "${DEPLOY_HOST:?set DEPLOY_HOST to the server (an ssh host)}"
KEY=$(grep '^QDRANT_API_KEY=' .env | cut -d= -f2-)
LOCAL=http://localhost:6333
DIR=$(mktemp -d)
trap 'rm -rf "$DIR"' EXIT

for c in $(curl -fsS -H "api-key: $KEY" "$LOCAL/collections" \
           | python3 -c 'import sys, json; print(" ".join(c["name"] for c in json.load(sys.stdin)["result"]["collections"]))'); do
  name=$(curl -fsS -X POST -H "api-key: $KEY" "$LOCAL/collections/$c/snapshots" \
         | python3 -c 'import sys, json; print(json.load(sys.stdin)["result"]["name"])')
  curl -fsS -H "api-key: $KEY" -o "$DIR/$c.snapshot" "$LOCAL/collections/$c/snapshots/$name"
  curl -fsS -X DELETE -H "api-key: $KEY" "$LOCAL/collections/$c/snapshots/$name" >/dev/null
  echo "$c: $(du -h "$DIR/$c.snapshot" | cut -f1)"
done

ssh "$DEPLOY_HOST" 'rm -rf ~/deploy/snapshots && mkdir -p ~/deploy/snapshots'
scp -q "$DIR"/*.snapshot "$DEPLOY_HOST":deploy/snapshots/
ssh -t "$DEPLOY_HOST" 'set -e
  KEY=$(sudo grep "^QDRANT_API_KEY=" /srv/iytebot/.env | cut -d= -f2-)
  for f in ~/deploy/snapshots/*.snapshot; do
    c=$(basename "$f" .snapshot)
    curl -fsS -H "api-key: $KEY" -F "snapshot=@$f" \
      "http://127.0.0.1:6333/collections/$c/snapshots/upload?priority=snapshot" >/dev/null
    echo "$c restored"
  done
  rm -rf ~/deploy/snapshots'
