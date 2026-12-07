# The server behind simulator.danieljvera.com

The live demo runs on one small AWS server that is always on. Visitors reach it through Cloudflare.

```
visitor  ->  Cloudflare (simulator.danieljvera.com)  ->  Cloudflare Tunnel  ->  server on AWS
                                                                                 cloudflared -> Streamlit on localhost:8501
```

- **The server** is one EC2 instance (`t4g.small`, Amazon Linux 2023) in `us-east-2`. It clones this repository and runs `app.py` with Streamlit as a service. Streamlit listens on localhost only.
- **The tunnel** is the `cloudflared` program on the server. It opens an outbound connection to Cloudflare, and Cloudflare sends visitors down that connection. Streamlit's live connection to the browser (a WebSocket) travels the same way.
- **Nothing connects in.** The server's security group (its firewall) has no inbound rules, and there is no SSH key. Commands reach the server through AWS Systems Manager (SSM), which the server also calls outbound.
- **Both services start on boot** and restart if they stop. After each start a warm-up runs the dashboard once and tries each economic scenario, so the first visitor does not wait for its caches to fill. The warm-up takes about a minute and a half.

## Files

| File | What it is |
|---|---|
| `main.tf`, `variables.tf`, `outputs.tf` | Terraform: the instance, its security group and its permissions |
| `backend.hcl.example` | Template for `backend.hcl`, which names the S3 bucket that holds the Terraform state |
| `bootstrap.sh` | Runs once on the server's first boot: installs everything and sets up the two services |
| `warm_up.py` | Runs on the server after each start of the dashboard: fills its caches |
| `simulator.sh` | Run from your machine: update the live app, check on it, read its logs, patch it |
| `store_tunnel_token.sh` | Run from your machine: copies the tunnel's secret token from Cloudflare into AWS |

Terraform keeps its state in a private S3 bucket with versioning turned on, so it does not depend on one machine. The bucket's name is read from `backend.hcl`, which is ignored by git. To set this up yourself, create such a bucket and copy `backend.hcl.example` to `backend.hcl` with its name.

## Update the live app

Push to `main`, then:

```bash
make deploy          # the same as hosting/aws/simulator.sh deploy
```

The server pulls the latest commit, installs any new requirements, restarts the dashboard and warms it up. The command returns when the dashboard is ready, after about a minute and a half. The dashboard is back within a few seconds of the restart, but until the warm-up finishes a visitor may wait up to half a minute for the page.

Other commands:

```bash
hosting/aws/simulator.sh status           # services, running commit, memory and disk
hosting/aws/simulator.sh logs             # the last log lines of the dashboard and the tunnel
hosting/aws/simulator.sh patch            # operating system updates, then a reboot (about 20 seconds offline)
hosting/aws/simulator.sh restart-tunnel   # after storing a new tunnel token
```

These need the AWS CLI, logged in (`aws login`), and `jq`.

## What it costs

About $17.50 a month at on-demand prices in `us-east-2`:

| Item | Per month |
|---|---|
| `t4g.small` instance, always on | $12.26 |
| Public IPv4 address (the server needs one to reach the internet) | $3.65 |
| 20 GB encrypted disk | $1.60 |
| Cloudflare Tunnel, SSM, the stored token | $0 |

The instance earns CPU credits while idle and spends them when busy. If it ran flat out for many hours the credits would run out and AWS would bill the extra, at most about $47 in a month of constant full load. Normal use costs nothing extra.

## Build it from nothing

1. Create the tunnel and store its token in AWS:
   ```bash
   wrangler tunnel create card-risk-simulator
   hosting/aws/store_tunnel_token.sh
   ```
2. Create the server. It is ready about five minutes after Terraform finishes:
   ```bash
   cd hosting/aws
   terraform init -backend-config=backend.hcl
   terraform apply
   ```
3. Point the address at the tunnel. In the Cloudflare dashboard, under DNS for `danieljvera.com`, the record for `simulator` is a proxied CNAME to `<tunnel id>.cfargotunnel.com`. `wrangler tunnel list` shows the tunnel id. See [`../cloudflare/README.md`](../cloudflare/README.md).

The server is only ever set up by its first boot. To change `bootstrap.sh`, or to start again from a clean machine, replace the server (about five minutes offline):

```bash
terraform apply -replace=aws_instance.simulator
```

## Take it down

```bash
cd hosting/aws
terraform destroy
aws ssm delete-parameter --name /card-risk-simulator/cloudflare-tunnel-token
wrangler tunnel delete card-risk-simulator
```

Then remove the `simulator` DNS record in the Cloudflare dashboard.

## The tunnel token

The token lets its holder serve `simulator.danieljvera.com`, so it is treated as a secret. It lives in AWS SSM Parameter Store as an encrypted value, `/card-risk-simulator/cloudflare-tunnel-token`. The server's role may read that one value and no other. The tunnel service reads it at each start and keeps it in memory only. It is not in this repository, in the Terraform state, or on the server's disk.

The dashboard itself runs as a separate user that may talk to localhost only, so it cannot reach the token or anything else on the network.

The warm-up uses two Streamlit addresses, `/_stcore/script-health-check` and `/_stcore/agent/`. The tunnel answers 404 for both, so only the server itself can use them.
