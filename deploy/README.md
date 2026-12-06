# Deploying İyteBot

Its own compose project in `/srv/iytebot` on a Linux server, behind a
reverse proxy (Caddy below). The scripts reach the server over ssh as
`$DEPLOY_HOST`, a host or an entry in `~/.ssh/config`:
`export DEPLOY_HOST=<server>`.

```
this machine ──ship.sh──> image ──> /srv/iytebot (api, qdrant, check-updates)
                                           ▲ network "iytebot"
internet ──443──> reverse proxy ──> iytebot-api:8000
```

## Once, on the server

```bash
sudo install -d /srv/iytebot
sudo install -d -o "$USER" -g "$USER" /srv/iytebot/data /srv/iytebot/preprocessing /srv/iytebot/preprocessing/data
sudo install -d -o "$USER" -g "$USER" -m 700 /srv/iytebot/backups
sudo install -m 600 /dev/null /srv/iytebot/.env && sudo vim /srv/iytebot/.env
```

A server with about 3 GB of memory wants 2 GB of swap for peaks.

`.env`: start from the local one, then

- `QDRANT_API_KEY`: a new one, `openssl rand -hex 32`
- `PSEUDONYM_KEY`: another, the same way; keep it (pseudonyms change with it)
- `ABUSE_EXEMPT=`, `RATELIMIT_EXEMPT=`: empty
- `QDRANT_URL`: drop it (compose sets it)

## Once, from this machine

```bash
rsync -a preprocessing/data/ "$DEPLOY_HOST":/srv/iytebot/preprocessing/data/   # corpora + index state
deploy/ship.sh          # build, load, start
deploy/copy_index.sh    # this machine's Qdrant collections -> the server's
```

Try it before there is a domain (local dev server stopped, same port):
`ssh -N -L 8000:127.0.0.1:8000 "$DEPLOY_HOST"`, then http://localhost:8000.

## Updating

`deploy/ship.sh`. `data/`, `preprocessing/data/` and the Qdrant volume
survive it.

## Backups

```
23:30 server: backup.py ──> /srv/iytebot/backups (14 days) ──00:00 rsync──> backup host
```

Each night `deploy/backup.py` (installed by `ship.sh`) copies the
database with SQLite's backup, checks it and gzips it: about a fifth of
the database a copy. Qdrant and the corpora aren't in it: re-indexing
rebuilds them. `.env` belongs in a password manager.

On the server, after adding a daily check on healthchecks.io:

```bash
crontab -e
30 23 * * * HC_PING_URL=https://hc-ping.com/<uuid> /usr/bin/python3 /srv/iytebot/backup.py
```

On a second machine, with a key that can only read that folder:

```bash
mkdir -p -m 700 ~/backups/iytebot   # rsync makes only the last folder
ssh-keygen -t ed25519 -N "" -f ~/.ssh/iytebot_backups
# appended on the server to ~/.ssh/authorized_keys:
#   command="rrsync -ro /srv/iytebot/backups",restrict <the .pub line>
crontab -e
0 0 * * * rsync -a --delete -e "ssh -i ~/.ssh/iytebot_backups" <server>: ~/backups/iytebot/
```

`--delete`: the second machine keeps the same 14 days, so deleted data
leaves both.

Restore:

```bash
cd /srv/iytebot && sudo docker compose stop api
mv data/app.db data/app.db.before-restore
gunzip -c backups/app-<date>.db.gz > data/app.db
sudo docker compose start api
```

After the first night, try one on a copy:
`gunzip -c backups/app-<date>.db.gz > /tmp/drill.db && sqlite3 /tmp/drill.db 'PRAGMA integrity_check; SELECT count(*) FROM messages' && rm /tmp/drill.db`

## When there is a domain

1. DNS: an A record for the domain to the server's address.
2. The reverse proxy joins the bot's network, e.g. in its compose file:
   ```yaml
   caddy:
     networks: [default, iytebot]
   networks:
     iytebot:
       external: true
   ```
3. Caddyfile:
   ```
   <domain> {
   	# images ride in the chat request as base64 (MAX_IMAGE_CHARS ~6 MB)
   	request_body {
   		max_size 10MB
   	}
   	encode zstd gzip
   	# no Permissions-Policy microphone=(): it kills the mic button
   	header {
   		Strict-Transport-Security "max-age=31536000"
   		X-Content-Type-Options nosniff
   		Referrer-Policy strict-origin-when-cross-origin
   		-Server
   	}
   	# answers stream: pass each piece on at once
   	reverse_proxy iytebot-api:8000 {
   		flush_interval -1
   	}
   }
   ```
4. `/srv/iytebot/.env`: `COOKIE_SECURE=1`; Google Cloud Console, the
   OAuth client: add `https://<domain>` to Authorized JavaScript origins.
5. Uptime monitoring: `https://<domain>/health`.
