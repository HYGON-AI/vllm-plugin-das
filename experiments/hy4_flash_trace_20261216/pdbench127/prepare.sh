#!/bin/bash
set -eu
source "$(dirname "$0")/client_env.sh"
mkdir -p "$N/prep"
exec 200>"$N/prep/prepare.lock"
flock -n 200
python3 -I -c 'import importlib.metadata; assert importlib.metadata.version("vllm")=="0.24.0"'
vllm --version
python3 -I "$KIT" selftest-client --model-path "$N/ref_tokenizer" >"$N/prep/selftest.log" 2>&1 || { tail -20 "$N/prep/selftest.log"; exit 1; }
for bucket in 256k 1m; do
    dest="$N/prep/$bucket"
    python3 -I "$KIT" prepare --workdir "$dest" --profile "hy4-flash-$bucket" --model-path "$N/ref_tokenizer" --vendor HYGON --served-model-name hy4-flash-int4-w4a8 --p-url http://127.0.0.1:29420 --d-url http://127.0.0.1:29430 > "$dest.log" 2>&1 || { tail -20 "$dest.log"; exit 1; }
    printf '%s\n' "$bucket prepared"
done
