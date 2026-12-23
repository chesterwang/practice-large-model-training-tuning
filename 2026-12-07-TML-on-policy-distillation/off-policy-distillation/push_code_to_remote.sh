#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Load remote server config from .env
set -a
source "${SCRIPT_DIR}/.env"
set +a

: "${REMOTE_HOST:?REMOTE_HOST is not set in .env}"
: "${REMOTE_PORT:?REMOTE_PORT is not set in .env}"

cd "${SCRIPT_DIR}/.."
rsync -av -e "ssh -p ${REMOTE_PORT}" --exclude='uv.lock' --exclude='.venv' --exclude='.git' --exclude='.env' . ${REMOTE_HOST}:/root/workspace/1_practice-large-model-training-tuning
