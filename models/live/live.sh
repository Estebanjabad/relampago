#!/bin/bash
# Live surge warnings on this machine.
#   bash ~/models/live/live.sh start [hours]   start (default: stop by itself after 8 h; 0 = run until stopped)
#   bash ~/models/live/live.sh stop
#   bash ~/models/live/live.sh status          running?, latest minute, storms and their surge probabilities, alerts
#   bash ~/models/live/live.sh log             follow the log (Ctrl-C to leave)
#   bash ~/models/live/live.sh view            build the storm viewer's Live tab data (storm_viewer/site/live.json) from this run
# Output: ~/live_out/latest.json (latest minute), minutes.parquet (every scored storm-minute), live.log.
OUT=~/live_out; WORK=~/live_work; PIDF=$OUT/live.pid; LOG=$OUT/live.log
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
running() { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }

case "$1" in
  start)
    if running; then echo "already running (pid $(cat "$PIDF"))"; exit 0; fi
    H=${2:-8}; MIN=$(( H * 60 ))
    cd "$HOME" || exit 1
    [ -f "$LOG" ] && mv "$LOG" "$OUT/live_$(date -u +%Y%m%d_%H%M).log"
    rm -f "$OUT/latest.json"
    [ -f "$OUT/minutes.parquet" ] && mv "$OUT/minutes.parquet" "$OUT/minutes_$(date -u +%Y%m%d_%H%M).parquet"
    setsid nohup python -E -P -W ignore "$HERE/live_surge.py" aws --work "$WORK" --out "$OUT" --minutes "$MIN" \
      > "$LOG" 2>&1 < /dev/null &
    echo $! > "$PIDF"
    echo "started (pid $!)$( [ "$H" -gt 0 ] && echo ", stops by itself after $H h" ). Warm-up takes ~5 min; then: bash $0 status"
    ;;
  stop)
    if running; then kill "$(cat "$PIDF")"; sleep 3; running && kill -9 "$(cat "$PIDF")"; rm -f "$PIDF"; echo "stopped"
    else echo "not running"; rm -f "$PIDF"; fi
    ;;
  status)
    if running; then echo "RUNNING (pid $(cat "$PIDF"), since $(ps -o lstart= -p "$(cat "$PIDF")"))"; else echo "NOT RUNNING"; fi
    [ -f "$OUT/latest.json" ] && python -E -P - "$OUT/latest.json" "$LOG" <<'EOF'
import json, sys, re, datetime as dt
d = json.load(open(sys.argv[1]))
m = dt.datetime.fromisoformat(d['minute']); age = (dt.datetime.now(dt.timezone.utc) - m).total_seconds() / 60
loc = (m - dt.timedelta(hours=3)).strftime('%H:%M')
obj = d['objects']; sc = [o for o in obj if o['p'] is not None]
print(f"latest minute {m:%Y-%m-%d %H:%M} UTC ({loc} Córdoba), {age:.0f} min ago | storm objects {len(obj)}, scored {len(sc)} "
      f"| alert threshold {d['threshold']:.2f}")
for o in sorted(sc, key=lambda o: -o['p'])[:8]:
    print(f"  object {o['id']:5d}  {o['lat']:.2f}, {o['lon']:.2f}  GLM {o['glm_10m']:4d} flashes/10 min  age {o['age']:3d} min  "
          f"surge probability {o['p']:.2f}{'  ALERT' if o['alert'] else ''}")
try:
    al = [l.strip() for l in open(sys.argv[2]) if 'ALERT [' in l]
    print(f"alerts this run: {len(al)}" + ('' if not al else '; last: ' + al[-1].split(' | ')[0] + ' objects ' + re.search(r'ALERT (\[.*?\])', al[-1]).group(1)))
except FileNotFoundError:
    pass
EOF
    [ -f "$LOG" ] && { echo "--- log"; tail -n 3 "$LOG"; }
    ;;
  log) tail -f "$LOG" ;;
  view) cd "$HOME" && python -E -P -W ignore "$HERE/build_live_view.py" --out "$OUT" --work "$WORK" --label "Live run" ;;
  *) sed -n 2,8p "$0" ;;
esac
