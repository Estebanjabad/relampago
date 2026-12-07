#!/bin/bash
# Live surge warnings on this machine.
#   bash ~/models/live/live.sh start [hours]   start (default: stop by itself after 8 h; 0 = run until stopped);
#                                              once Cloudflare is set up, also updates the live page every minute
#   bash ~/models/live/live.sh stop
#   bash ~/models/live/live.sh status          running?, latest minute, storms and their surge probabilities, alerts
#   bash ~/models/live/live.sh log             follow the log (Ctrl-C to leave)
#   bash ~/models/live/live.sh setup-r2        enter the Cloudflare R2 bucket and API token (once), then test them
#   bash ~/models/live/live.sh page            upload the live page now (it is also uploaded at every start)
#   bash ~/models/live/live.sh view            build the storm viewer's Live tab data (storm_viewer/site/live.json) from this run
# Output: ~/live_out/latest.json (latest minute), minutes.parquet (every scored storm-minute), live.log.
# Set LIVE_NO_PUBLISH=1 to run without updating the live page.
OUT=~/live_out; WORK=~/live_work; PIDF=$OUT/live.pid; LOG=$OUT/live.log
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../.." && pwd)
CONF=~/.config/relampago
mkdir -p "$OUT"
running() { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }
r2_ready() { [ -f "$CONF/r2.env" ] && [ -f "$CONF/r2.curl" ]; }
r2_url() { r2_ready && echo "$(sed -n 's/^R2_PUBLIC_URL=//p' "$CONF/r2.env")/index.html"; }

case "$1" in
  start)
    if running; then echo "already running (pid $(cat "$PIDF"))"; exit 0; fi
    H=${2:-8}; MIN=$(( H * 60 ))
    cd "$HOME" || exit 1
    [ -f "$LOG" ] && mv "$LOG" "$OUT/live_$(date -u +%Y%m%d_%H%M).log"
    rm -f "$OUT/latest.json"
    [ -f "$OUT/minutes.parquet" ] && mv "$OUT/minutes.parquet" "$OUT/minutes_$(date -u +%Y%m%d_%H%M).parquet"
    PUB=()
    if r2_ready && [ -z "$LIVE_NO_PUBLISH" ]; then
      python3 "$ROOT/storm_viewer/parts/build_live_site.py" > /dev/null && PUB=(--publish)
    fi
    setsid nohup python -E -P -W ignore "$HERE/live_surge.py" aws --work "$WORK" --out "$OUT" --minutes "$MIN" "${PUB[@]}" \
      > "$LOG" 2>&1 < /dev/null &
    echo $! > "$PIDF"
    echo "started (pid $!)$( [ "$H" -gt 0 ] && echo ", stops by itself after $H h" ). Warm-up takes ~5 min; then: bash $0 status"
    if [ ${#PUB[@]} -gt 0 ]; then echo "live page (updates every minute after warm-up): $(r2_url)"
    elif ! r2_ready; then echo "(live page not set up: bash $0 setup-r2)"; fi
    ;;
  stop)
    if running; then kill "$(cat "$PIDF")"
      for _ in $(seq 60); do running || break; sleep 1; done      # up to 1 min: it saves and marks the page as stopped
      running && kill -9 "$(cat "$PIDF")"; rm -f "$PIDF"; echo "stopped"
    else echo "not running"; rm -f "$PIDF"; fi
    ;;
  status)
    if running; then echo "RUNNING (pid $(cat "$PIDF"), since $(ps -o lstart= -p "$(cat "$PIDF")"))"; else echo "NOT RUNNING"; fi
    r2_ready && echo "live page: $(r2_url)"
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
    [ -f "$LOG" ] && { echo "--- log"; grep -v " UTC | " "$LOG" | tail -n 3; tail -n 2 "$LOG"; }
    ;;
  log) tail -f "$LOG" ;;
  setup-r2)
    if [ ! -t 0 ]; then
      echo "setup-r2 asks for your keys, so it needs a terminal where you can type: run it in your own SSH session"
      echo "(not with ! in Claude Code: that has no keyboard, and pasted keys would end up in the chat)."; exit 1
    fi
    echo "Cloudflare R2 settings (see models/live/CLOUDFLARE.md). They are saved in $CONF, readable by you only."
    read -rp "Account ID (32 characters, R2 overview page): " ACC
    read -rp "Bucket name: " BUCKET
    read -rp "Public bucket URL (https://pub-....r2.dev): " URL
    read -rp "API token Access Key ID: " KEY
    read -rsp "API token Secret Access Key (hidden): " SECRET; echo
    [[ "$ACC" =~ ^[0-9a-f]{32}$ ]] || { echo "the account ID should be 32 characters 0-9 a-f"; exit 1; }
    [[ "$URL" =~ ^https:// ]] || { echo "the public URL should start with https://"; exit 1; }
    [ -n "$BUCKET" ] && [ -n "$KEY" ] && [ -n "$SECRET" ] || { echo "bucket, key and secret are all needed"; exit 1; }
    ( umask 077; mkdir -p "$CONF"
      printf 'R2_ACCOUNT_ID=%s\nR2_BUCKET=%s\nR2_PUBLIC_URL=%s\n' "$ACC" "$BUCKET" "${URL%/}" > "$CONF/r2.env"
      printf 'user = "%s:%s"\naws-sigv4 = "aws:amz:auto:s3"\n' "$KEY" "$SECRET" > "$CONF/r2.curl" )
    chmod 600 "$CONF/r2.env" "$CONF/r2.curl"
    cd "$HOME" && python -E -P "$HERE/r2.py" test && python3 "$ROOT/storm_viewer/parts/build_live_site.py" > /dev/null \
      && python -E -P "$HERE/r2.py" page
    ;;
  page) cd "$HOME" && python3 "$ROOT/storm_viewer/parts/build_live_site.py" > /dev/null && python -E -P "$HERE/r2.py" page ;;
  view) cd "$HOME" && python -E -P -W ignore "$HERE/build_live_view.py" --out "$OUT" --work "$WORK" --label "Live run" ;;
  *) sed -n 2,13p "$0" ;;
esac
