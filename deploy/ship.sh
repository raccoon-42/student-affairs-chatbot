#!/usr/bin/env bash
# Builds the image for the server (amd64) on this machine and loads it there
# with docker-compose.prod.yml, then restarts the stack. The server's 3 GB are
# shared with the offices' sites: too little to build on. Asks for the
# server's sudo password once. Usage: deploy/ship.sh
set -euo pipefail
cd "$(dirname "$0")/.."

docker buildx build --platform linux/amd64 -t iytebot:latest --load .
docker save iytebot:latest | gzip | ssh pafta 'mkdir -p ~/deploy && cat > ~/deploy/iytebot.tar.gz'
scp -q docker-compose.prod.yml pafta:deploy/iytebot-compose.yaml
scp -q deploy/backup.py pafta:deploy/iytebot-backup.py
ssh -t pafta 'set -e
  sudo docker load -i ~/deploy/iytebot.tar.gz
  sudo install -m 644 ~/deploy/iytebot-compose.yaml /srv/iytebot/compose.yaml
  sudo install -m 755 ~/deploy/iytebot-backup.py /srv/iytebot/backup.py
  rm ~/deploy/iytebot.tar.gz ~/deploy/iytebot-compose.yaml ~/deploy/iytebot-backup.py
  cd /srv/iytebot && sudo docker compose up -d
  sudo docker image prune -f >/dev/null'
