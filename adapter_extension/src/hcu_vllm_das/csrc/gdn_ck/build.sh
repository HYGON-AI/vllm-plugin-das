set -eu
here=$(cd "$(dirname "$0")" && pwd)
source_root=/usr/local/lib/python3.12/site-packages/aiter_meta/3rdparty/composable_kernel
prefill=$source_root/example_hcu/ck_tile/21_gdn/prefill
destination=${1:-"${HOME}/.local/lib/vllm-hcu/libgdn_ck_v1.so"}
mkdir -p "$(dirname "$destination")"
build=$(mktemp -d "$(dirname "$destination")/.gdn-ck-build-XXXXXX")
trap 'rm -rf "$build"' EXIT
header=ck_tile/ops/gdn/pipeline/chunk_delta_h_wave_reg_pipeline.hpp
mkdir -p "$build/$(dirname "$header")"
python3 - "$source_root/include/$header" "$build/$header" <<'PY'
import pathlib, sys
text = pathlib.Path(sys.argv[1]).read_text()
for name in ('static CVec load_state(', 'static void store_final_state('):
    start = text.index(name)
    end = text.index('\n    }', start)
    section = text[start:end]
    for old, new in [('(kd_base) * kVD + vv_base', '(vv_base) * kHD + kd_base'),
                     ('make_tuple(number<1>{}, number<kVD>{})', 'make_tuple(number<kHD>{}, number<1>{})')]:
        assert section.count(old) == 1, name
        section = section.replace(old, new)
    text = text[:start] + section + text[end:]
for old, new in [
    ('bool FinalStateSeqZero = false>', 'bool FinalStateSeqZero = false, bool ExportCheckpoint = false>'),
    ('LdsStorage& smem) const', 'LdsStorage& smem, float* snapshot = nullptr, index_t target_chunk = -1) const'),
    ('            compute_k_stage(number<1>{});', '''            compute_k_stage(number<1>{});
            if constexpr(ExportCheckpoint)
                if(lc == target_chunk)
                    static_for<0, kKTiles, 1>{}([&](auto kt) {
                        store_final_state(snapshot, state[kt], kt * 16, vv_base);
                    });'''),
]:
    assert text.count(old) == 1, old
    text = text.replace(old, new)
pathlib.Path(sys.argv[2]).write_text(text)
PY
compile() {
    /opt/dtk/bin/hipcc -x hip --offload-arch=gfx936 -O3 -std=c++17 -fPIC -w -I"$build" -I"$prefill" -I"$source_root/include" -c "$1" -o "$build/$2.o"
}
for name in cumsum kkt recompute; do
    (compile "$prefill/gdn_${name}_instance.cpp" "$name") &
    pids="${pids:-} $!"
done
compile "$here/slot.hip" slot
for pid in $pids; do wait "$pid"; done
/opt/dtk/bin/hipcc --offload-arch=gfx936 -shared "$build"/{slot,cumsum,kkt,recompute}.o -o "$build/ck_slot.tmp.so"
mv "$build/ck_slot.tmp.so" "$destination"
