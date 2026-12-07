#!/bin/bash
# Look after the live simulator server from this machine.
#
#   hosting/aws/simulator.sh deploy           run the latest commit on the main branch (make deploy)
#   hosting/aws/simulator.sh status           services, running commit, memory and disk
#   hosting/aws/simulator.sh logs             the last log lines of the dashboard and the tunnel
#   hosting/aws/simulator.sh restart-tunnel   restart cloudflared, e.g. after storing a new token
#   hosting/aws/simulator.sh patch            install operating system updates, then reboot
#
# The server accepts no inbound connections, so there is no SSH. Each command is sent through
# AWS Systems Manager (SSM) Run Command, and the server is found by its Project tag.
#
# Needs the AWS CLI (logged in) and jq.

set -euo pipefail

PROJECT=card-risk-simulator
REGION=${SIMULATOR_REGION:-us-east-2}

find_server() {
    aws ec2 describe-instances --region "$REGION" \
        --filters "Name=tag:Project,Values=$PROJECT" "Name=instance-state-name,Values=running" \
        --query 'Reservations[].Instances[].InstanceId' --output text
}

run_on_server() {
    # Run a shell script on the server as root, wait for it, and print what it printed.
    local script=$1 server command_id status
    server=$(find_server)
    if [[ -z "$server" || "$server" == *$'\t'* ]]; then
        echo "Expected exactly one running instance tagged Project=$PROJECT, found: '${server:-none}'" >&2
        exit 1
    fi
    command_id=$(aws ssm send-command --region "$REGION" --instance-ids "$server" \
        --document-name AWS-RunShellScript --comment "simulator.sh" \
        --parameters "$(jq -n --arg script "$script" '{commands: [$script], executionTimeout: ["900"]}')" \
        --query Command.CommandId --output text)
    while true; do
        sleep 3
        status=$(aws ssm get-command-invocation --region "$REGION" --command-id "$command_id" \
            --instance-id "$server" --query Status --output text 2>/dev/null || echo Pending)
        case "$status" in Pending | InProgress | Delayed) ;; *) break ;; esac
    done
    aws ssm get-command-invocation --region "$REGION" --command-id "$command_id" --instance-id "$server" \
        --query '[StandardOutputContent, StandardErrorContent]' --output text
    if [[ "$status" != "Success" ]]; then
        echo "The command ended with status $status." >&2
        exit 1
    fi
}

PREAMBLE='set -euo pipefail
cd /opt/card-risk/app
run_as_app() { runuser -u cardrisk -- env HOME=/opt/card-risk "$@"; }
'

case "${1:-}" in
deploy)
    # Restarting the dashboard waits for its warm-up, so it is ready for visitors when this returns.
    run_on_server "$PREAMBLE"'
before=$(run_as_app git rev-parse --short HEAD)
run_as_app git pull --quiet --ff-only
run_as_app /opt/card-risk/venv/bin/pip install --quiet -r requirements.txt
systemctl restart card-risk-simulator
echo "Was at $before. Now running: $(run_as_app git log -1 --format="%h %s")"
echo "Dashboard: $(systemctl is-active card-risk-simulator)   Tunnel: $(systemctl is-active card-risk-tunnel)"
'
    ;;
status)
    run_on_server "$PREAMBLE"'
echo "Dashboard: $(systemctl is-active card-risk-simulator || true)   Tunnel: $(systemctl is-active card-risk-tunnel || true)"
echo "Health check: $(curl -s -m 5 http://127.0.0.1:8501/_stcore/health || echo failed)"
echo "Running: $(run_as_app git log -1 --format="%h %s (%cd)" --date=short)"
echo "Up since: $(uptime -s)"
free -m | sed -n "1,3p"
df -h / | sed -n "1,2p"
'
    ;;
logs)
    # matplotlib logs hundreds of "findfont" warnings per page view on Linux (fonts the charts name
    # as fallbacks are not installed); those lines are left out here.
    run_on_server '
journalctl -u card-risk-simulator -n 20000 --no-pager -o short | grep -v findfont | tail -n 40
echo
journalctl -u card-risk-tunnel -n 20 --no-pager -o short
'
    ;;
restart-tunnel)
    run_on_server '
systemctl restart card-risk-tunnel
sleep 5
echo "Tunnel: $(systemctl is-active card-risk-tunnel)"
'
    ;;
patch)
    # The site is offline for about 20 seconds while the server reboots, then warms up again.
    run_on_server '
dnf upgrade -y --quiet --releasever=latest
systemd-run --on-active=10 systemctl reboot
echo "Updates installed. Rebooting in 10 seconds."
'
    ;;
*)
    sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
    ;;
esac
