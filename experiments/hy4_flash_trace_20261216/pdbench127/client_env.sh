set -eu
export N=/model_copy/chenhw5_hy4_night_20261216
cd "$N"
export VIRTUAL_ENV="$N/client024" PATH="$N/client024/bin:/usr/local/bin:/usr/bin:/bin"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export XDG_CACHE_HOME="$N/client_cache" TMPDIR="$N/tmp" NO_PROXY='*' no_proxy='*'
unset PYTHONPATH HTTPS_PROXY HTTP_PROXY http_proxy https_proxy
export KIT="$N/repo/inference_bench/pd_single/kit/pdbench.py"
test "$(sha256sum "$KIT" |cut -d' ' -f1)" = e0d4c7108a9abc2e845373bc30f6d61757b09f08f6d44059ffa292990a14a672
export HY4_BENCH_CPU_ONLY=1
