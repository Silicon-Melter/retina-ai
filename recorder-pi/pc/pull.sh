#!/usr/bin/env bash
# Run on your analysis PC: copy packed camera-days from the Pi into data/raw over the LAN,
# verify each copied day, and only then (with --delete) remove the verified files from the Pi's SSD.
#   pc/pull.sh my-pi              # copy + verify
#   pc/pull.sh my-pi --delete     # ... then delete verified days on the Pi
set -euo pipefail
pi=${1:?Pi host (ssh name)}; del=${2:-}
dest=${DEST:-$HOME/retina-data/raw}
py=${PY:-python3}  # needs pandas and pyarrow
check=$(dirname "$0")/../recorder/check_packed.py
new=$(rsync -a --out-format='%n' --include='*/' --include='*.parquet' --exclude='*' \
  "$pi:/srv/retina/raw/" "$dest/" | grep '\.parquet$' || true)
echo "copied: ${new:-nothing new}"
ok=()
# verify what was just copied; with --delete, also every day still on the Pi (it may have been copied earlier)
[[ "$del" == --delete ]] && new+=$'\n'$(ssh "$pi" "cd /srv/retina/raw && ls */*.parquet 2>/dev/null" || true)
for day in $(echo "$new" | grep parquet | sed 's#.*/##; s#\.parquet##' | sort -u); do
  if "$py" "$check" --root "$dest" --date "$day" | tail -1 | grep -q ", 0 bad,"; then ok+=("$day"); else echo "CHECK FAILED $day"; fi
done
echo "verified days: ${ok[*]:-none}"
if [[ "$del" == --delete && ${#ok[@]} -gt 0 ]]; then
  for day in "${ok[@]}"; do ssh "$pi" "rm -f /srv/retina/raw/*/$day.parquet"; done
  echo "deleted verified days on $pi"
fi
