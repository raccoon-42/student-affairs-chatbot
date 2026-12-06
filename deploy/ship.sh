#!/usr/bin/env bash
# Builds the image for the server (amd64) on this machine and loads it there
# with docker-compose.prod.yml, then restarts the stack: a small server has
# too little memory to build on. Asks for the server's sudo password once.
# Usage: DEPLOY_HOST=<server> deploy/ship.sh
set -euo pipefail
cd "$(dirname "$0")/.."
: "${DEPLOY_HOST:?set DEPLOY_HOST to the server (an ssh host)}"

docker buildx build --platform linux/amd64 -t iytebot:latest --load .
docker save iytebot:latest | gzip | ssh "$DEPLOY_HOST" 'mkdir -p ~/deploy && cat > ~/deploy/iytebot.tar.gz'
scp -q docker-compose.prod.yml "$DEPLOY_HOST":deploy/iytebot-compose.yaml
scp -q deploy/backup.py "$DEPLOY_HOST":deploy/iytebot-backup.py
ssh -t "$DEPLOY_HOST" 'set -e
  sudo docker load -i ~/deploy/iytebot.tar.gz
  sudo install -m 644 ~/deploy/iytebot-compose.yaml /srv/iytebot/compose.yaml
  sudo install -m 755 ~/deploy/iytebot-backup.py /srv/iytebot/backup.py
  rm ~/deploy/iytebot.tar.gz ~/deploy/iytebot-compose.yaml ~/deploy/iytebot-backup.py
  cd /srv/iytebot && sudo docker compose up -d
  sudo docker image prune -f >/dev/null'
