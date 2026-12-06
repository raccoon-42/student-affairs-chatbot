# Deploying İyteBot

Its own Docker Compose project on a Linux server, behind a reverse proxy.

```mermaid
flowchart LR
  subgraph server ["server: /srv/iytebot"]
    api["api"] --> qdrant[("Qdrant")]
    api --> db[("SQLite<br/>data/app.db")]
    updates["check-updates"] --> qdrant
  end
  you["your machine"] -- "deploy/ship.sh<br/>builds the image" --> api
  students -- HTTPS --> proxy["reverse proxy<br/>(Caddy)"] --> api
```

The scripts reach the server over ssh: `export DEPLOY_HOST=<server>`.

## 1. Server, once

```bash
sudo install -d /srv/iytebot
sudo install -d -o "$USER" -g "$USER" /srv/iytebot/{data,preprocessing,preprocessing/data}
sudo install -d -o "$USER" -g "$USER" -m 700 /srv/iytebot/backups
sudo install -m 600 /dev/null /srv/iytebot/.env && sudo vim /srv/iytebot/.env
```

`.env`: start from your local one, then

| key | value |
|---|---|
| `QDRANT_API_KEY` | a new one: `openssl rand -hex 32` |
| `PSEUDONYM_KEY` | a new one, the same way; keep it, pseudonyms change with it |
| `ABUSE_EXEMPT`, `RATELIMIT_EXEMPT` | empty |
| `QDRANT_URL` | removed: compose sets it |

About 3 GB of memory? Give the server 2 GB of swap for peaks.

## 2. First deploy, from your machine

```bash
rsync -a preprocessing/data/ "$DEPLOY_HOST":/srv/iytebot/preprocessing/data/   # corpora
deploy/ship.sh          # build, load, start
deploy/copy_index.sh    # your Qdrant collections -> the server's
```

Before there is a domain: `ssh -N -L 8000:127.0.0.1:8000 "$DEPLOY_HOST"`,
then http://localhost:8000 (your dev server stopped).

## 3. Updates

`deploy/ship.sh`. The database, the corpora and Qdrant survive it.

## 4. Backups

```mermaid
flowchart LR
  db[("data/app.db")] -- "23:30 backup.py<br/>checked, gzipped" --> copies["/srv/iytebot/backups<br/>last 14 days"]
  copies -- "00:00 rsync<br/>read-only key" --> second["second machine<br/>~/backups/iytebot"]
  copies -. "ping" .-> hc["healthchecks.io"]
```

Only the database: Qdrant and the corpora come back by re-indexing, and
`.env` belongs in a password manager. A copy is about a fifth of the
database.

**On the server**, after adding a daily check on healthchecks.io, `crontab -e`:

```
30 23 * * * HC_PING_URL=https://hc-ping.com/<uuid> /usr/bin/python3 /srv/iytebot/backup.py
```

**On a second machine:**

```bash
mkdir -p -m 700 ~/backups/iytebot
ssh-keygen -t ed25519 -N "" -f ~/.ssh/iytebot_backups
```

The key goes on the server, in `~/.ssh/authorized_keys`, allowed to read
the backups and nothing else:

```
command="rrsync -ro /srv/iytebot/backups",restrict <iytebot_backups.pub>
```

Then the second machine's `crontab -e` (`--delete`: both keep the same 14
days, so deleted data leaves both):

```
0 0 * * * rsync -a --delete -e "ssh -i ~/.ssh/iytebot_backups" <server>: ~/backups/iytebot/
```

<details>
<summary>Restore, and a drill after the first night</summary>

```bash
cd /srv/iytebot && sudo docker compose stop api
mv data/app.db data/app.db.before-restore
gunzip -c backups/app-<date>.db.gz > data/app.db
sudo docker compose start api
```

Drill, on a copy:

```bash
gunzip -c backups/app-<date>.db.gz > /tmp/drill.db
sqlite3 /tmp/drill.db 'PRAGMA integrity_check; SELECT count(*) FROM messages'
rm /tmp/drill.db
```

</details>

## 5. Going live on a domain

1. DNS: an A record for the domain to the server's address.
2. The reverse proxy joins the bot's network, in its compose file:
   ```yaml
   caddy:
     networks: [default, iytebot]
   networks:
     iytebot:
       external: true
   ```
3. The Caddyfile, below.
4. `/srv/iytebot/.env`: `COOKIE_SECURE=1`. In Google Cloud Console's OAuth
   client, add `https://<domain>` to Authorized JavaScript origins.
5. Uptime monitoring on `https://<domain>/health`.

<details>
<summary>Caddyfile</summary>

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

</details>
