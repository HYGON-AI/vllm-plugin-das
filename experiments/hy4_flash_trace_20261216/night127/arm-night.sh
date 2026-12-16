set -eu
test "$(hostname -s)" = pod2c2
h=/root/chenhw5-hy4-20261216
cd "$h"
/usr/bin/python3 -Bu night.py check
unit=chenhw5-hy4-night-20261216
systemd-run --unit="$unit" --on-calendar='2026-12-16 23:00:00 Asia/Shanghai' --timer-property=AccuracySec=1s --property=Type=oneshot --property=TimeoutStartSec=27000 --property=StandardOutput=append:"$h/night.log" --property=StandardError=inherit /usr/bin/python3 -Bu "$h/night.py" run
systemctl show "$unit.timer" --property=ActiveState,NextElapseUSecRealtime,AccuracyUSec
systemctl show "$unit.service" -p ExecStart --no-pager
