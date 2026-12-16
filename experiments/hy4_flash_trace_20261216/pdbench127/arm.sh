#!/bin/bash
set -eu
test "$(hostname -s)" = pod2c2
cd /root/chenhw5-hy4-20261216
unit=chenhw5-hy4-pdbench-20261216
test "$(date +%s)" -lt "$(date -d '2026-12-16 15:55:00 UTC' +%s)"
test ! -e /model_copy/chenhw5_hy4_night_20261216/started
if systemctl is-active --quiet chenhw5-hy4-night-20261216.timer; then systemctl stop chenhw5-hy4-night-20261216.timer; fi
systemd-run --unit="$unit" --on-calendar='2026-12-16 15:55:00 UTC' --timer-property=AccuracySec=1s --property=Type=simple --property=TimeoutStopSec=310s --property=RuntimeMaxSec=infinity --property=StandardOutput=append:"$PWD/pdbench.log" --property=StandardError=inherit /usr/bin/python3 -Bu "$PWD/controller.py" run
systemctl show "$unit.timer" -p NextElapseUSecRealtime -p ActiveState
systemctl show "$unit.service" -p RuntimeMaxUSec -p ExecStart
