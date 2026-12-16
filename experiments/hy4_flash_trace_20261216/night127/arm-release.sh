set -eu
h=/root/chenhw5-hy4-20261216
cd "$h"
role=$1
unit=chenhw5-hy4-release-20261216
test -s day.json
systemd-run --unit="$unit" --on-calendar='2026-12-16 18:57:00 Asia/Shanghai' --timer-property=AccuracySec=1s --property=Type=oneshot --property=TimeoutStartSec=420 --property=StandardOutput=append:"$h/release.log" --property=StandardError=inherit /usr/bin/python3 -Bu "$h/handover.py" release "$role"
systemctl show "$unit.timer" --property=ActiveState,NextElapseUSecRealtime,AccuracyUSec
systemctl show "$unit.service" -p ExecStart --no-pager
