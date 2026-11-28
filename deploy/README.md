# Deploying İyteBot

The bot runs beside the offices' sites on the `pafta` server (Ubuntu 24.04,
2 vCPU, 3 GB): its own compose project in `/srv/iytebot`, behind the Caddy
of `/srv/pafta`.

```
Mac ──ship.sh──> image ──> /srv/iytebot (api, qdrant, check-updates)
                                  ▲ network "iytebot"
internet ──443──> Caddy (/srv/pafta) ──> iytebot-api:8000
```

## Once, on the server (`ssh pafta`)

```bash
# swap 384 MB -> 2 GB: the bot and the panel's video work can peak together
sudo swapoff /swapfile && sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile \
  && sudo mkswap /swapfile && sudo swapon /swapfile

sudo install -d /srv/iytebot
sudo install -d -o ali -g ali /srv/iytebot/data /srv/iytebot/preprocessing /srv/iytebot/preprocessing/data
sudo install -m 600 /dev/null /srv/iytebot/.env && sudo vim /srv/iytebot/.env
```

`.env`: start from the local one, then

- `QDRANT_API_KEY`: a new one, `openssl rand -hex 32`
- `PSEUDONYM_KEY`: another, the same way; keep it (pseudonyms change with it)
- `ABUSE_EXEMPT=`, `RATELIMIT_EXEMPT=`: empty
- `QDRANT_URL`: drop it (compose sets it)

## Once, from the Mac

```bash
rsync -a preprocessing/data/ pafta:/srv/iytebot/preprocessing/data/   # corpora + index state
deploy/ship.sh          # build, load, start
deploy/copy_index.sh    # this machine's Qdrant collections -> the server's
```

Try it before there is a domain (local dev server stopped, same port):
`ssh -N -L 8000:127.0.0.1:8000 pafta`, then http://localhost:8000.

## Updating

`deploy/ship.sh`. `data/`, `preprocessing/data/` and the Qdrant volume
survive it.

## When there is a domain

1. DNS: an A record for the domain to `185.8.131.215`.
2. `/srv/pafta/compose.yaml`: Caddy joins the bot's network.
   ```yaml
   caddy:
     networks: [default, iytebot]
   networks:
     iytebot:
       external: true
   ```
3. `/srv/pafta/Caddyfile`:
   ```
   <domain> {
   	# images ride in the chat request as base64 (MAX_IMAGE_CHARS ~6 MB)
   	request_body {
   		max_size 10MB
   	}
   	encode zstd gzip
   	# not the sites' (site-headers): their microphone=() kills the mic button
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
   Then `cd /srv/pafta && sudo docker compose up -d`.
4. `/srv/iytebot/.env`: `COOKIE_SECURE=1`; Google Cloud Console, the
   OAuth client: add `https://<domain>` to Authorized JavaScript origins.
5. `uptime.sh`: add `https://<domain>/health`.
