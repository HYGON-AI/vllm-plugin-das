#!/bin/bash
set -eu
source "$(dirname "$0")/client_env.sh"
bucket=$1
role=$2
experiment=$3
work=$4
instance=$5
log="$instance/services/${role}16/server.log"
mkdir -p "$work/logs"
python3 -I "$N/manifest.py" "$bucket" "$role" "$experiment" "$work" "$instance"
python3 -I "$KIT" doctor --workdir "$work" --role "$role" --server-log "$log" > "$work/logs/doctor-$role.log" 2>&1 || { tail -22 "$work/logs/doctor-$role.log"; exit 2; }
rc=0
scan=()
# The vendor permits additional tiers. Keep collecting D for the internal 25 ms target.
if [[ $role == d ]]; then scan=(--stop-after-fail 0); fi
python3 -I "$KIT" run "${scan[@]}" --workdir "$work" --role "$role" --server-log "$log" || rc=$?
res="$work/out/${role}_only/result.json"
test -s "$res" || exit 3
python3 -I "$KIT" report --tiers "$res" > "$work/tiers-$role.md"
python3 -I "$N/report_internal.py" "$res" >"$work/internal-$role.json" || echo 'Check internal summary, original result retained'
for r in p d; do test -s "$work/out/${r}_only/result.json" || exit "$rc"; done
archive="$work/HYGON_W4A8_internal_${bucket}.tar.gz"
python3 -I "$KIT" package --workdir "$work" --out "$archive"
python3 -I "$KIT" verify-package "$archive"
python3 -I "$KIT" report "$archive" --format md >"$work/report.md"
exit "$rc"
