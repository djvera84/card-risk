# Cloudflare's part in simulator.danieljvera.com

Cloudflare holds the DNS for `danieljvera.com` and connects `simulator.danieljvera.com` to the server on AWS. The server itself is described in [`../aws/README.md`](../aws/README.md).

## What is set up

| Piece | Setting |
|---|---|
| Cloudflare Tunnel | Named `card-risk-simulator`. The `cloudflared` program on the server keeps it open. `wrangler tunnel list` shows it and its id. |
| DNS record | `simulator`, type CNAME, target `<tunnel id>.cfargotunnel.com`, proxied (orange cloud). |
| Routing to the dashboard | Decided on the server, in `/etc/cloudflared/config.yml` (written by `../aws/bootstrap.sh`): requests for `simulator.danieljvera.com` go to Streamlit on `localhost:8501`. |
| Workers | None on this address. |

A visitor's request reaches Cloudflare, travels down the tunnel to the server, and comes back the same way. Cloudflare provides the HTTPS certificate and caches the dashboard's static files. Streamlit's live connection to the browser (a WebSocket) uses the same route.

The DNS record was edited by hand in the Cloudflare dashboard. The `wrangler` login used for everything else can read the zone but cannot change DNS records.

## Fallback: the Streamlit Community Cloud copy

The dashboard is also still deployed at `https://credit-policy-simulator.streamlit.app`, where it was hosted before. That copy goes to sleep when idle, so it is slow to open, but it needs no server.

If the AWS server is down and cannot be fixed quickly, the Worker in [`fallback/`](fallback/) can take the address over. It serves one page that shows the Streamlit Community Cloud copy in a full-page frame:

```bash
cd hosting/cloudflare/fallback
wrangler deploy        # the address now shows the Streamlit Community Cloud copy
wrangler delete        # later: remove the Worker, and the address goes back to the server
```

A Worker route is answered before the DNS record is used, so no DNS change is needed in either direction.
