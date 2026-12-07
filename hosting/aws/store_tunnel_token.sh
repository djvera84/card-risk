#!/bin/bash
# Copy the Cloudflare Tunnel's token into AWS SSM Parameter Store, where the server reads it.
#
#   hosting/aws/store_tunnel_token.sh
#
# The token is a secret: whoever holds it can serve simulator.danieljvera.com. This script never
# prints it and never writes it to a file. `wrangler tunnel run` fetches the token and hands it to
# the cloudflared program in the TUNNEL_TOKEN environment variable. Here CLOUDFLARED_PATH tells
# wrangler to start this script in place of cloudflared, and the script passes the token straight
# to AWS, which stores it encrypted (a SecureString).
#
# Needs wrangler (logged in to Cloudflare) and the AWS CLI (logged in).

set -euo pipefail

PROJECT=card-risk-simulator
TUNNEL_NAME=${TUNNEL_NAME:-$PROJECT}
REGION=${SIMULATOR_REGION:-us-east-2}
TUNNEL_TOKEN_PARAMETER=${TUNNEL_TOKEN_PARAMETER:-/$PROJECT/cloudflare-tunnel-token}

if [[ "${1:-}" == "tunnel" ]]; then
    ##### Second pass: wrangler has started this script in place of cloudflared #####
    # printf is part of the shell, so the token is never visible as a command argument.
    aws ssm put-parameter --region "$REGION" --name "$TUNNEL_TOKEN_PARAMETER" --type SecureString \
        --overwrite --description "Cloudflare Tunnel token for the credit policy simulator" \
        --value file://<(printf '%s' "$TUNNEL_TOKEN") > /dev/null
    exit 0
fi

##### First pass #####
SCRIPT=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
# Run wrangler from an empty folder so it does not read this repository's Worker settings.
cd "$(mktemp -d)"
CLOUDFLARED_PATH="$SCRIPT" wrangler tunnel run "$TUNNEL_NAME" > /dev/null
aws ssm add-tags-to-resource --region "$REGION" --resource-type Parameter \
    --resource-id "$TUNNEL_TOKEN_PARAMETER" --tags "Key=Project,Value=$PROJECT"
aws ssm describe-parameters --region "$REGION" \
    --parameter-filters "Key=Name,Values=$TUNNEL_TOKEN_PARAMETER" \
    --query 'Parameters[].[Name, Type, LastModifiedDate]' --output text
echo "Stored. If the server is already running, restart its tunnel: hosting/aws/simulator.sh restart-tunnel"
