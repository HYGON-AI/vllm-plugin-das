#!/usr/bin/env bash
# Run in a fresh directory. Only edit a private copy of the plugin.
set -euo pipefail
source_dir=$(cd "$(dirname "$0")" && pwd)
kv=$(cd "$KVSERVE_SRC" && pwd)
(cd "$kv" && sha256sum -c "$source_dir/kvserve.sha256")
mkdir plugin
cp -r "$source_dir/../../adapter_extension/src/hcu_vllm_das" plugin/
attn=plugin/hcu_vllm_das/attention
mv "$attn/flash_attn.py" "$attn/_dense_flash.py"
cp "$source_dir/flash_attn.py" "$source_dir/hbm_codec.py" "$attn/"
hcu=$kv/vllm-performance/src/kvserve_v1/compression/runtime/hcu
cp "$hcu/native_operators.py" "$hcu/operators/paged_encode.py" "$hcu/operators/paged_restore.py" "$attn/"
python "$kv/kvserve/operators/team/operators/build_runtime.py" --out "$PWD/native"
hipcc -O3 --offload-arch=gfx936 -fPIC -shared "$source_dir/pages.hip" -o "$attn/pages.so"
