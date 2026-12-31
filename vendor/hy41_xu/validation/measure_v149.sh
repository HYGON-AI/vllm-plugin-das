#!/bin/bash
set -euo pipefail
umask 077
cd /workspace
r=$1
b=$2
model=/model/Hy4.1-flash-INT4-PerChannel
export PYTHONDONTWRITEBYTECODE=1 UCX_LOG_LEVEL=error VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HOME=/workspace/$r/home TMPDIR=/workspace/$r/tmp XDG_CACHE_HOME=/workspace/$r/cache
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
unset PYTHONPATH
echo 'cluster setup'
test -s "$model/model.safetensors.index.json"
test "$(cat clitar.rc)" = 0
test "$(cat setup.rc)" = 0
mkdir -p /state/hy41-client
tar -xf /workspace/client/pinned024.tar -C /state/hy41-client
sed -i '1c#!/state/hy41-client/bin/python' /state/hy41-client/bin/vllm
client(){
 (
  source /workspace/scripts/kit_disk.env
  export PATH=/state/hy41-client/bin:/usr/local/bin:/usr/bin:/bin
  export PYTHONNOUSERSITE=1 NUMBA_NUM_THREADS=1 PYTHONPYCACHEPREFIX=/state/hy41-client/pycache
  if [ "$1" = version ];then vllm --version;exit;fi
  if [ "$1" = manifest ];then python3 -Iu /workspace/manifest_b.py "$r" "$b";exit;fi
  exec python3 -Iu "$kit" "$@"
 )
}
/state/hy41-client/bin/python -IB /workspace/index_dependencies_disk.py
client version >"$r/version.log" 2>&1
test "$(tail -1 "$r/version.log")" = 0.24.0
test -L "$r/datasets"
test ! -e "$r/out/d_only/result.json"
test ! -e "$r/serve.log"
note(){ echo "$(date '+%F %T') $*" |tee "$r/status"; }
srv=''
finish(){
 rc=$?
 trap - EXIT
 if test -n "$srv" && kill -0 "$srv" 2>/dev/null;then
   kill -TERM "$srv"
   wait "$srv" || :
 fi
 if test "$rc" = 0;then note complete;else note "failed rc=$rc";fi
 exit "$rc"
}
trap finish EXIT
note 'launch'
test "$(cat warm.rc)" = 0
python3 -BSu serve_v149.py "$r" "$b" >"$r/serve.log" 2>&1 &
srv=$!
for _ in $(seq 1 5760);do
 if ! kill -0 "$srv" 2>/dev/null;then exit 13;fi
 if grep -q 'Application startup complete' "$r/serve.log" && curl --noproxy '*' -fsS --max-time 6 http://127.0.0.1:31948/health;then break;fi
 sleep 5
done
grep -q 'Application startup complete' "$r/serve.log"
grep -q 'GPU KV cache size:' "$r/serve.log"
grep -q 'DP8 target warmup FULL' "$r/serve.log"
grep -q 'synthetic_acceptance_length' "$r/serve.log"


test "$(grep -c 'D8_MLS_ACTIVE rank' "$r/serve.log")" -ge 328 || { echo 'not all routed layers confirmed';exit 16; }
if [[ "$r" == calib* ]];then
  note 'untimed calibration on held-out requests'
  python3 -BSu /workspace/calibrate.py "$r" >"$r/calibrate.log" 2>&1
  exit 0
fi
for _ in {1..90};do
 if [ "$(grep -c 'HY41_D8_FRONTEND' "$r/serve.log")" -ge 8 ] && [ "$(grep -c 'Application startup complete' "$r/serve.log")" -ge 8 ];then break; fi
 kill -0 "$srv" 2>/dev/null || exit 13
 sleep 1
done
test "$(grep -c 'HY41_D8_FRONTEND' "$r/serve.log")" -ge 8 || { echo 'missing multiprocess affinity';exit 17; }
echo "DP metadata fast path $(grep -c DP8_LOCAL_SUM_READY "$r/serve.log") / 8"
echo "Packed ID receipts $(grep -c 'PACKED_STAGE_CHECK True' "$r/serve.log") / 8"
test "$(grep -Ec 'D8_FUSE fused_index19_42' "$r/serve.log")" -ge 8 || { echo 'missing fused top511';exit 23; }
test "$(grep -c 'D8_WIRE_EXACT rank' "$r/serve.log")" -ge 328 || { echo 'wire equivalence not confirmed';exit 24; }
test "$(grep -c 'D8_WIRE_CAPTURE 48' "$r/serve.log")" -ge 328 || { echo 'wire graph not active';exit 25; }
test "$(grep -c 'D8_SPLIT64_EXACT rank' "$r/serve.log")" -eq 328 || { echo 'missing split64 equivalence';exit 28; }
test "$(grep -Ec 'HY41_KERNEL_ACTIVE DG24_OC_(42|48)_(8192|16384)' "$r/serve.log")" -ge 32 || exit 35
test "$(grep -c 'D8_DFLY28_QDQ 40 ' "$r/serve.log")" -ge 8 || exit 36
test "$(grep -Ec 'D8_FUSE key45_rows_(42|48)$' "$r/serve.log")" -ge 16 || { echo 'key fusion missing';exit 45; }
test "$(grep -c 'D8_FUSE pool46_rows_48' "$r/serve.log")" -ge 8 || { echo 'no live 48-row pool capture';exit 46; }
test "$(grep -c 'Application startup complete' "$r/serve.log")" -ge 8 || exit 47
test "$(grep -c 'D8_MAIN_SHARED disabled aux' "$r/serve.log")" -ge 8 || exit 55
! grep -q "D8_SHARED_OVERLAP: aux stream issued" "$r/serve.log" || exit 56
for rows in 42 48;do
 test "$(grep -Ec "D8_FUSE mask58_rows_${rows}_i(32|64)" "$r/serve.log")" -ge 8 || { echo "V58 no full router capture for $rows";exit 58; }
done

test "$(grep -Ec 'D8_DFLY60_GREEDY 8 ' "$r/serve.log")" -ge 8 || { echo 'missing DFly greedy capture';exit 60; }
test "$(grep -Ec 'D8_FUSE private61_42_512' "$r/serve.log")" -ge 8 || { echo 'missing MLA private slots capture';exit 61; }
test "$(grep -Ec 'D8_FUSE private61_42_2048' "$r/serve.log")" -ge 8 || { echo 'missing MLA private slots capture';exit 61; }
test "$(grep -Ec 'D8_FUSE private61_48_512' "$r/serve.log")" -ge 8 || { echo 'missing MLA private slots capture';exit 61; }
test "$(grep -Ec 'D8_FUSE private61_48_2048' "$r/serve.log")" -ge 8 || { echo 'missing MLA private slots capture';exit 61; }
test "$(grep -Ec 'D8_DFLY62_MLA .*\(1, 40, 32, 576\) \(1, 40, 2176\).* real32' "$r/serve.log")" -ge 40 || { echo 'missing DFly actual H32 capture';exit 62; }
test "$(grep -Ec 'D8_FUSE shared58_rows_42' "$r/serve.log")" -ge 8 || { echo 'missing shared FFN capture';exit 58; }
test "$(grep -Ec 'D8_FUSE shared58_rows_48' "$r/serve.log")" -ge 8 || { echo 'missing shared FFN capture';exit 58; }
for n in 12 18;do
 for msg in "mask58_rows_${n}_i" "shared58_rows_${n}" "private61_${n}_512" "private61_${n}_2048";do
   test "$(grep -c "D8_FUSE $msg" "$r/serve.log")" -ge 8 || { echo "missing C16 kernel: $msg";exit 71; }
 done
done
test "$(grep -c 'D8_DFLY60_GREEDY 2 ' "$r/serve.log")" -ge 8 || exit 71
test "$(grep -Ec 'D8_DFLY62_MLA .*\(1, 10, 32, 576\) .* real32' "$r/serve.log")" -ge 40 || exit 71
test "$(grep -c 'DG80_BOUND' "$r/serve.log")" -ge 8 || exit 80
for op in router latent_up shared_gate_up shared_down;do
 test "$(grep -c "DG80_CAPTURE $op 12 " "$r/serve.log")" -ge 8 || { echo "no full coverage for $op";exit 81; }
done
# D113/D130 supersede D78 in current dispatch order for the same FP8 shapes.
# Keep the D78 check when it is used, otherwise require equivalent graph-capture
# markers instead of failing a healthy service during validation.
d78_hits=$(grep -Ec 'D78_HIT .*graph=1' "$r/serve.log" || true)
d78_replacements=$(grep -Ec 'D113_PACKED_M12 |D130_PACKED_M48 ' "$r/serve.log" || true)
if [ "$d78_hits" -lt 32 ] && [ "$d78_replacements" -lt 32 ]; then
    echo 'missing D78 graph coverage and D113/D130 replacement coverage'
    exit 78
fi
if [ "$d78_hits" -lt 32 ]; then
    echo "D78 graph markers replaced by D113/D130 graph coverage: $d78_replacements"
fi
for gate in 'D8_DFLY90 write5 2' 'D8_D90B_CORRECTION 2 ' 'D89_DRAFT_HEAD 10 3977';do
    test "$(grep -c "$gate" "$r/serve.log")" -ge 8 || { echo "missing: $gate"; exit 91; }
done
test "$(grep -c 'D102_CAPTURE_M12_WIRE8' "$r/serve.log")" -eq 328 || exit 94
test "$(grep -c 'D8_FUSE h16_mqa_12_g2' "$r/serve.log")" -ge 8 || exit 95
test "$(grep -c 'D106_MQA12 32768 2 4 ' "$r/serve.log")" -eq 96 || exit 106
test "$(grep -c "D103_CAPTURE_M12_TN24313" "$r/serve.log")" -eq 328 || exit 103
test "$(grep -c 'D111_DRAFT_CAPTURE 18432 3072 NN 3966' "$r/serve.log")" -eq 40 || exit 111
test "$(grep -c 'D111_DRAFT_CAPTURE 3072 9216 TN 24281' "$r/serve.log")" -eq 40 || exit 111
test "$(grep -c 'D111_DRAFT_CAPTURE 8192 3072 TN 24316' "$r/serve.log")" -eq 40 || exit 111
test "$(grep -c 'D111_DRAFT_CAPTURE 3072 8192 TN 24316' "$r/serve.log")" -eq 40 || exit 111
test "$(grep -c 'D111_DRAFT_CAPTURE 8192 1024 NN 3962' "$r/serve.log")" -eq 40 || exit 111
test "$(grep -c 'D109_DFLY_CORR_M2' "$r/serve.log")" -ge 8 || exit 109
test "$(grep -c 'D113_PACKED_M12 3072 16384 ' "$r/serve.log")" -eq 240 || exit 113
test "$(grep -c 'D113_PACKED_M12 3072 8192 ' "$r/serve.log")" -eq 88 || exit 113
test "$(grep -c 'D113_PACKED_M12 1024 16384 ' "$r/serve.log")" -eq 240 || exit 113
test "$(grep -c 'D113_PACKED_M12 1024 8192 ' "$r/serve.log")" -eq 88 || exit 113
test "$(grep -c 'D114_ENGRAM_M48' "$r/serve.log")" -eq 32 || exit 114
test "$(grep -c 'D116_WRITE_POOL 48 ' "$r/serve.log")" -eq 96 || exit 116
test "$(grep -c 'D117_SCALE_M48' "$r/serve.log")" -eq 96 || exit 117
test "$(grep -c 'D124_WINDOW_M48 ' "$r/serve.log")" -eq 240 || exit 124
test "$(grep -c 'D125_LOOKUP48 ' "$r/serve.log")" -eq 32 || exit 125
test "$(grep -c 'D125_NORM48 ' "$r/serve.log")" -eq 32 || exit 126
for tag in 'D8_DFLY90 write5 8' 'D8_D90B_CORRECTION 8 TN 24320' 'D89_DRAFT_HEAD 40 3959' 'D8_FUSE h16_mqa_48_g3';do
 test "$(grep -c "$tag" "$r/serve.log")" -ge 8 || exit 127
done
for op in router latent_up latent_down shared_gate_up shared_down qkv;do
 test "$(grep -c "DG80_CAPTURE $op 48 " "$r/serve.log")" -ge 8 || exit 127
done
test "$(grep -c 'D128_DRAFT_M40 18432 3072 NN 2653' "$r/serve.log")" -eq 40 || exit 131
test "$(grep -c 'D128_DRAFT_M40 3072 9216 TN 24282' "$r/serve.log")" -eq 40 || exit 131
test "$(grep -c 'D128_DRAFT_M40 8192 3072 NN 3959' "$r/serve.log")" -eq 40 || exit 131
test "$(grep -c 'D128_DRAFT_M40 3072 8192 TN 24282' "$r/serve.log")" -eq 40 || exit 131
test "$(grep -c 'D128_DRAFT_M40 8192 1024 NN 2190' "$r/serve.log")" -eq 40 || exit 131
test "$(grep -c 'DG80_CAPTURE dense122_gateup 48 NN 3485' "$r/serve.log")" -eq 8 || exit 131
test "$(grep -c 'DG80_CAPTURE dense129_down 48 TN 24282' "$r/serve.log")" -eq 8 || exit 131
test "$(grep -c 'DG80_CAPTURE dense122_gate 48 NN 3959' "$r/serve.log")" -eq 8 || exit 131
test "$(grep -c 'DG80_CAPTURE dense122_out 48 TN 24282' "$r/serve.log")" -eq 8 || exit 131
test "$(grep -c 'DG80_CAPTURE dense122_qb 48 NN 3959' "$r/serve.log")" -eq 8 || exit 131
test "$(grep -c 'D130_PACKED_M48 3072 16384 ' "$r/serve.log")" -eq 240 || exit 131
test "$(grep -c 'D130_PACKED_M48 3072 8192 ' "$r/serve.log")" -eq 88 || exit 131
test "$(grep -c 'D130_PACKED_M48 1024 16384 ' "$r/serve.log")" -eq 240 || exit 131
test "$(grep -c 'D130_PACKED_M48 1024 8192 ' "$r/serve.log")" -eq 88 || exit 131
test "$(grep -c 'D132_MQA48 32768 3 4 ' "$r/serve.log")" -eq 96 || exit 132
test "$(grep -c 'D135_DFLY_CORR_M8' "$r/serve.log")" -ge 8 || exit 135
test "$(grep -c 'D136_SIG_GATE_M48' "$r/serve.log")" -eq 328 || exit 136
test "$(grep -c 'D139_CAPTURE_M48_TN24282' "$r/serve.log")" -eq 328 || exit 139
test "$(grep -c 'D144_ACTIVE' "$r/serve.log")" -ge 8 || exit 144
test "$(grep -c 'Binding worker subprocess' "$r/serve.log")" -ge 8 || exit 147
test "$(grep -c 'D149_SUM_RMS_M48' "$r/serve.log")" -eq 328 || exit 149
note 'V149 C64 shared plus routed BF16 RMS'    
(
 source /workspace/scripts/kit_disk.env
 export PATH=/state/hy41-client/bin:/usr/local/bin:/usr/bin:/bin
 export PYTHONNOUSERSITE=1 NUMBA_NUM_THREADS=1 PYTHONPYCACHEPREFIX=/state/hy41-client/pycache
 python3 -Iu /workspace/bench_64_only.py "$r" "$b" >"$r/bench.log" 2>&1
)
if [ "${D8_PROFILE:-0}" = 1 ];then
 note 'post-test high load trace'
 python3 -BSu /workspace/trace66a.py "$r" >"$r/trace.log" 2>&1 || echo 'post-test trace unavailable'
fi

grep -c 'D76_READY .* FP32_BITS_OK' "$r/serve.log" || :
grep -c 'D76_HIT m=12 ' "$r/serve.log" || :
grep -c 'D87_ACTIVE' "$r/serve.log" || :
