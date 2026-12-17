#!/bin/bash
set -euo pipefail
test "$(hostname -s)" = pod2c2
cd /root/chenhw5-hy4-20261216
test "$(date +%s)" -lt "$(date -d '2026-12-17 03:59:30 UTC' +%s)"
test ! -e "$PWD/noon_r0.log"
old=chenhw5-hy4-p-noon-20261217
new=chenhw5-hy4-p-r0-20261217
systemctl is-active --quiet "$old.timer"
test "$(systemctl show "$old.service" -p ActiveState --value)" = inactive
/usr/bin/python3 -Bu "$PWD/bench11/noon_r0.py" check
systemd-run --unit="$new" --on-calendar='2026-12-17 04:00:00 UTC' \
    --timer-property=AccuracySec=1s --property=Type=simple --property=TimeoutStopSec=310s \
    --property=RuntimeMaxSec=infinity --property=StandardOutput=append:"$PWD/noon_r0.log" \
    --property=StandardError=inherit /usr/bin/python3 -Bu "$PWD/bench11/noon_r0.py" run
systemctl is-active --quiet "$new.timer"
systemctl stop "$old.timer"
test "$(systemctl show "$old.timer" -p ActiveState --value)" = inactive
systemctl show "$new.timer" -p ActiveState -p NextElapseUSecRealtime
systemctl show "$new.service" -p ActiveState -p ExecStart
