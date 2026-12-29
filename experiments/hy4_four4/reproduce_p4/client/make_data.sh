#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Make only the specified reproduction inputs. Never start the server or client.
set -euo pipefail
: "${KIT:?set KIT to the original pdbench.py}"
: "${TOKENIZER:?set TOKENIZER to a local tokenizer directory}"
: "${1:?usage: bash make_data.sh NEW_DATA_ROOT [1m|256k|edge|edge38|long34|both]}"
bucket=${2:-both}
case "$bucket" in 1m|256k|edge|edge38|long34|both) ;; *) echo "Expected 1m, 256k, edge, edge38, long34 or both" >&2; exit 2;; esac
here=$(cd "$(dirname "$0")" && pwd)
KIT=$(realpath -e "$KIT")
TOKENIZER=$(realpath -e "$TOKENIZER")
dataset=$(dirname "$KIT")/dataset
py=$(command -v "${PYTHON:-python3}")
export KIT TOKENIZER HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
umask 077
printf '%s  %s\n' \
    e0d4c7108a9abc2e845373bc30f6d61757b09f08f6d44059ffa292990a14a672 "$KIT" \
    8c09f462f6b19cabdf1bbd606d61df6925ea0f21dd4b824584ddad43a89b52d4 "$dataset/gen_prefix_dataset.py" \
    e0bd6450960637e4f850d9555533db00f5c5214b2858e9b4c91b45dd9c6c6723 "$dataset/gen_dataset.py" | sha256sum -c -
mkdir -- "$1"
root=$(realpath -e "$1")
generate() {
    local b=$1 file=$2 count=$3 offset=$4 ratio=$5
    ( cd "$dataset"
      "$py" -B -s gen_prefix_dataset.py --tokenizer "$TOKENIZER" --scenario "hy4-flash-$b" \
        --prefix-hit-ratio "$ratio" --num-prompts "$count" --offset-base "$offset" \
        --out "$root/$b/$file.jsonl" > "$root/$b/$file.gen.log" 2>&1 )
}
verify_inputs() {
    "$py" -B "$here/client.py" --check-inputs --data "$root" --bucket "$1" > "$root/$1.inputs.json"
    echo "$1 verified"
}
if [[ $bucket == long34 ]]; then
    mkdir "$root/256k"
    generate 256k warm_edge 80 24190700 0.9544753086419753
    # Disjoint suffix offsets. Preserve original row indices and RNG sequence.
    while read -r name offset first last; do
        generate 256k part 1000 "$offset" 0.9544753086419753
        sed -n "${first},${last}p" "$root/256k/part.jsonl" >> "$root/256k/$name.jsonl"
        mv "$root/256k/part.gen.log" "$root/256k/$name.$first.gen.log"
        rm -- "$root/256k/part.jsonl"
    done <<'BLOCKS'
c34_r1 24192200 1 220
c34_r1 24190280 221 420
c34_r1 24190380 421 620
c34_r1 24190580 621 820
c34_r1 24190680 821 1000
c34_r2 24192700 1 200
c34_r2 24193572 201 328
c34_r2 24189972 329 428
c34_r2 24191372 429 528
c34_r2 24191972 529 628
c34_r2 24192572 629 728
c34_r2 24192772 729 828
c34_r2 24193372 829 928
c34_r2 24193572 929 1000
BLOCKS
    mkdir "$root/client"
    cp "$here"/{client,results}.py "$root/client/"
    patch -s -d "$root/client" -p0 < "$here/long34.patch"
    (cd "$root/client" && sha256sum -c - <<'SUMS'
b5bb0de9b4bbb3c88da9385505d556199cf9de09f44091e94e474ea380d44476  client.py
b21b97d9b367f08585f8d3654969935251f5b7b72371076d0b5c3d2a2cea197d  results.py
SUMS
    )
    here="$root/client"
    verify_inputs 256k
    exit 0
fi
if [[ $bucket == edge38 ]]; then
    mkdir "$root/256k"
    generate 256k warm_edge 80 24190700 0.9544753086419753
    # Disjoint suffix offsets. Preserve original row indices and RNG sequence.
    while read -r name offset first last; do
        generate 256k part 380 "$offset" 0.9544753086419753
        sed -n "${first},${last}p" "$root/256k/part.jsonl" >> "$root/256k/$name.jsonl"
        mv "$root/256k/part.gen.log" "$root/256k/$name.$first.gen.log"
        rm -- "$root/256k/part.jsonl"
    done <<'BLOCKS'
c38_r1 24191400 1 100
c38_r1 24191600 101 200
c38_r1 24192400 201 300
c38_r1 24192120 301 380
c38_r2 24193140 1 60
c38_r2 24194080 61 120
c38_r2 24190332 121 168
c38_r2 24191002 169 198
c38_r2 24191972 199 228
c38_r2 24193242 229 258
c38_r2 24190142 259 278
c38_r2 24190502 279 298
c38_r2 24194182 299 318
c38_r2 24194462 319 338
c38_r2 24195142 339 358
c38_r2 24195422 359 378
c38_r2 24193392 379 380
BLOCKS
    "$py" -B "$here/client.py" --check-inputs --data "$root" --bucket 256k --tiers 38 > "$root/edge38.inputs.json"
    echo 'C38 verified'
    exit 0
fi
if [[ $bucket == edge ]]; then
    mkdir "$root/256k"
    generate 256k warm_edge 80 24190700 0.9544753086419753
    # Keep the original sample index and full generator count in each half.
    for spec in 'c34_r1 340 1001 2001' 'c34_r2 340 3301 3601' \
                'c36_r1 360 4301 4601' 'c36_r2 360 5301 5601'; do
        read -r name n first second <<< "$spec"
        half=$((n / 2))
        generate 256k "${name}_a" "$n" "$((24190000 + first - 1))" 0.9544753086419753
        generate 256k "${name}_b" "$n" "$((24190000 + second - 1 - half))" 0.9544753086419753
        ( cd "$root/256k"
          { head -n "$half" "${name}_a.jsonl"; tail -n "$half" "${name}_b.jsonl"; } > "$name.jsonl"
          rm -- "${name}_a.jsonl" "${name}_b.jsonl" )
    done
    "$py" -B "$here/client.py" --check-inputs --data "$root" --bucket 256k --tiers 34,36 > "$root/edge.inputs.json"
    echo 'C34/C36 verified'
    exit 0
fi
if [[ $bucket != 256k ]]; then
    mkdir "$root/1m"
    # Use the complete C6 input files. The C1 source files supply the original disjoint warmup.
    for spec in 'c1_r2 c1_r2 4101000' 'c1_r3 c1_r3 4201000' 'c6 c6_r1 4006000' 'c6_r2 c6_r2 4106000'; do
        read -r source_name name offset <<< "$spec"
        if [[ -n ${ORIGINAL_1M:-} ]]; then
            cp -- "$ORIGINAL_1M/dataset_hy4flash_1m_prefix94_ponly100_$source_name.jsonl" "$root/1m/$name.jsonl"
        else
            generate 1m "$name" 100 "$offset" 0.9420388146911519
        fi
    done
    ( cd "$root/1m"
      printf '%s  %s\n' \
        4f84adba1e9db3bb3b31f06bd36fcc26a9e3e4fa33c518f6be813896557cee53 c1_r2.jsonl \
        04ab0508f215ba4dc1d57d046a1847982bbad2914d2a1d4f1f76734da053c498 c1_r3.jsonl | sha256sum -c -
      { tail -n 8 c1_r2.jsonl; head -n 92 c1_r3.jsonl; } > warm.jsonl )
    verify_inputs 1m
fi
if [[ $bucket != 1m ]]; then
    mkdir "$root/256k"
    for spec in 'warm 80 18050000' 'c24_r1 240 18051000' 'c24_r2 240 18052000' \
                'c30_r1 300 18053000' 'c30_r2 300 18054000'; do
        read -r name count offset <<< "$spec"
        generate 256k "$name" "$count" "$offset" 0.9544753086419753
    done
    verify_inputs 256k
fi
