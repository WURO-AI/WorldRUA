#!/usr/bin/env bash
# The harness's command-line client with this deployment's Python: bin/rsr_cli.sh <port> <command> [args]
. "$(dirname "$0")/_env.sh"
PORT=$1; shift
if [ -n "${RSR_ENV_SETUP:-}" ]; then . "$RSR_ENV_SETUP"; fi
RSR_PORT=$PORT PYTHONPATH="$R${PYTHONPATH:+:$PYTHONPATH}" exec "${RSR_PYTHON:-python3}" -m rsr.cli "$@"
