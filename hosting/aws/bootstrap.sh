# First-boot setup of the simulator server. It runs once, as root, when the instance is created.
#
# Terraform (main.tf) puts a "#!/bin/bash" line and these settings in front of this file:
#   AWS_REGION, TUNNEL_TOKEN_PARAMETER, PUBLIC_HOSTNAME, REPOSITORY_URL, REPOSITORY_BRANCH,
#   PYTHON_PACKAGE, WARM_UP_SCRIPT_BASE64 (warm_up.py)
#
# It sets up two services that start on boot and restart if they stop:
#   card-risk-simulator   the Streamlit dashboard, listening on localhost port 8501
#   card-risk-tunnel      cloudflared, which carries visitors from Cloudflare to that port
#
# The log is /var/log/card-risk-bootstrap.log.

set -euxo pipefail
exec > >(tee /var/log/card-risk-bootstrap.log) 2>&1

APP_HOME=/opt/card-risk
APP_DIR=$APP_HOME/app
VENV=$APP_HOME/venv
APP_PORT=8501

##### Swap: 1 GB of headroom, so a burst of visitors slows the server down instead of killing it #####
dd if=/dev/zero of=/swapfile bs=1M count=1024 status=none
chmod 600 /swapfile
mkswap /swapfile
swapon /swapfile
echo '/swapfile none swap sw 0 0' >> /etc/fstab

##### Packages: git, Python and cloudflared #####
dnf install -y git "$PYTHON_PACKAGE"
curl -fsSL https://pkg.cloudflare.com/cloudflared.repo -o /etc/yum.repos.d/cloudflared.repo
dnf install -y cloudflared
CLOUDFLARED=$(command -v cloudflared)

##### Users: each service runs as its own user with no login and no special rights #####
useradd --system --home-dir "$APP_HOME" --create-home --shell /sbin/nologin cardrisk
useradd --system --home-dir /var/lib/cloudflared --create-home --shell /sbin/nologin cloudflared

run_as_app() {
    runuser -u cardrisk -- env HOME="$APP_HOME" "$@"
}

##### The dashboard: clone the repository and install it into a virtual environment #####
run_as_app git clone --branch "$REPOSITORY_BRANCH" "$REPOSITORY_URL" "$APP_DIR"
run_as_app "$PYTHON_PACKAGE" -m venv "$VENV"
run_as_app "$VENV/bin/pip" install --quiet --upgrade pip
cd "$APP_DIR"
run_as_app "$VENV/bin/pip" install --quiet -r requirements.txt

# After each start the service runs warm_up.py, which fills the dashboard's caches before the
# first visitor arrives. Terraform passes that file in base64.
set +x
echo "$WARM_UP_SCRIPT_BASE64" | base64 -d > /usr/local/bin/card-risk-warm-up
set -x
chmod 755 /usr/local/bin/card-risk-warm-up

# The dashboard needs no network except visitors arriving from cloudflared on this machine, so it
# is allowed to talk to localhost only. That also keeps it away from the instance's AWS credentials.
cat > /etc/systemd/system/card-risk-simulator.service <<UNIT
[Unit]
Description=Credit policy simulator (Streamlit dashboard)
After=network-online.target
Wants=network-online.target

[Service]
User=cardrisk
Group=cardrisk
WorkingDirectory=$APP_DIR
Environment=HOME=$APP_HOME
Environment=MPLCONFIGDIR=$APP_HOME/.cache/matplotlib
Environment=PYTHONUNBUFFERED=1
ExecStart=$VENV/bin/streamlit run app.py \\
    --server.address 127.0.0.1 --server.port $APP_PORT --server.headless true \\
    --server.fileWatcherType none --server.scriptHealthCheckEnabled true --server.enableAgentApi true
ExecStartPost=-/usr/local/bin/card-risk-warm-up
TimeoutStartSec=420
Restart=always
RestartSec=3
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=full
ProtectHome=true
IPAddressDeny=any
IPAddressAllow=localhost

[Install]
WantedBy=multi-user.target
UNIT

##### The tunnel #####
# Only requests for the public hostname reach the dashboard; anything else gets a 404. So do the
# two Streamlit addresses that only the warm-up on this machine needs.
install -d -m 755 /etc/cloudflared
cat > /etc/cloudflared/config.yml <<CONFIG
ingress:
  - hostname: $PUBLIC_HOSTNAME
    path: ^/_stcore/(agent|script-health-check)
    service: http_status:404
  - hostname: $PUBLIC_HOSTNAME
    service: http://127.0.0.1:$APP_PORT
  - service: http_status:404
CONFIG

# The tunnel token is a secret kept in SSM Parameter Store. It is read at each start and only
# ever held in memory: it is never written to this disk.
cat > /usr/local/bin/card-risk-tunnel <<TUNNEL
#!/bin/bash
set -euo pipefail
TUNNEL_TOKEN="\$(aws ssm get-parameter --region "$AWS_REGION" --name "$TUNNEL_TOKEN_PARAMETER" \\
    --with-decryption --query Parameter.Value --output text)"
export TUNNEL_TOKEN
exec "$CLOUDFLARED" tunnel --no-autoupdate --config /etc/cloudflared/config.yml run
TUNNEL
chmod 755 /usr/local/bin/card-risk-tunnel

cat > /etc/systemd/system/card-risk-tunnel.service <<UNIT
[Unit]
Description=Cloudflare Tunnel for $PUBLIC_HOSTNAME
After=network-online.target
Wants=network-online.target

[Service]
User=cloudflared
Group=cloudflared
Environment=HOME=/var/lib/cloudflared
ExecStart=/usr/local/bin/card-risk-tunnel
Restart=always
RestartSec=5
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=full
ProtectHome=true

[Install]
WantedBy=multi-user.target
UNIT

systemctl daemon-reload
systemctl enable --now card-risk-simulator.service card-risk-tunnel.service
echo "Bootstrap finished."
