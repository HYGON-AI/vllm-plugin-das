#!/bin/bash
set -euo pipefail
test "$(hostname -s)" = pod2c2
cd /root/chenhw5-hy4-20261216
test "$(date +%s)" -lt "$(date -d '2026-12-17 04:00:00 UTC' +%s)"
test ! -e "$PWD/noon_p.log"
unit=chenhw5-hy4-p-noon-20261217
/usr/bin/python3 -Bu "$PWD/bench8/noon_p.py" check
systemd-run --unit="$unit" --on-calendar='2026-12-17 04:00:00 UTC' \
  --timer-property=AccuracySec=1s --property=Type=simple --property=TimeoutStopSec=310s \
  --property=RuntimeMaxSec=infinity --property=StandardOutput=append:"$PWD/noon_p.log" \
  --property=StandardError=inherit /usr/bin/python3 -Bu "$PWD/bench8/noon_p.py" run
systemctl show "$unit.timer" -p NextElapseUSecRealtime -p ActiveState -p AccuracyUSec
systemctl show "$unit.service" -p ActiveState -p ExecStart
