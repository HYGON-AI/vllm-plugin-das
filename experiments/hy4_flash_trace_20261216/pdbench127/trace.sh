#!/bin/bash
set -eu
source "$(dirname "$0")/client_env.sh"
python3 -Iu "$N/trace_only.py" "$@"
