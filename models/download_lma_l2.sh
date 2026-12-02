#!/bin/bash
# Download the LMA level-2 archives listed in models/lma_l2_needed.csv into ~/lma_l2/ (GHRC, needs Earthdata login in ~/.netrc).
# Resumable: finished files are skipped. Usage: bash models/download_lma_l2.sh
set -u
cd /home/ejabad/lma_l2 || exit 1
grep -q YOUR_EARTHDATA ~/.netrc && { echo "~/.netrc still has the placeholders: put your Earthdata username and password in it first"; exit 1; }
tail -n +2 /home/ejabad/models/lma_l2_needed.csv | while IFS=, read -r title mb lma url; do
  if [ -s "$title" ] && gzip -t "$title" 2>/dev/null; then echo "have $title"; continue; fi
  echo "get  $title ($mb MB)"
  curl -sS -f -n -L -c ~/.urs_cookies -b ~/.urs_cookies --retry 5 -o "$title.part" "$url" && gzip -t "$title.part" && mv "$title.part" "$title" || { echo "FAILED $title"; rm -f "$title.part"; }
done
echo "done: $(ls RELAMP_LMA_*_level2.tar* | wc -l) archives in ~/lma_l2"
