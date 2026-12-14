#!/bin/bash
# The decision video end to end: record both parts (twin/video_decision.py), make the cards, assemble the MP4.
# Usage: twin/video_decision.sh CASE.json [--exit-model]   (CASE.json from python -m sim.case --out; ~15 min)
# Output: data/video/v2/retina_twin_decision.mp4 (simulation frames only; data/ is not committed)
cd "$(dirname "$0")/.."
PY=${PY:-python}
CASE=$1; X=$2; OUT=data/video/v2/frames
stop_twin() { for p in $(pgrep -f "planner.twin_demo"); do a=$(ps -o args= -p $p); case "$a" in *python\ -W\ ignore\ -m\ planner.twin_demo*) kill $p;; esac; done; sleep 3; }
start_twin() { stop_twin; nohup $PY -W ignore -m planner.twin_demo --case $CASE --manual --port 8097 $X "$@" > data/twin_demo.log 2>&1 &
  for i in $(seq 300); do grep -q "ready" data/twin_demo.log && return 0; sleep 2; done; echo "twin did not start"; exit 1; }
rm -rf $OUT; mkdir -p $OUT data/video/v2/cards
start_twin --lead 60
$PY -W ignore -m twin.video_decision --part main --case $CASE --out $OUT || exit 1
grep "twin_demo:" data/twin_demo.log | grep -v "vehicles on screen" > $OUT/main_twin.log
K=$($PY -c "import json; print(json.load(open('$OUT/main.json'))['usual_index'])")
start_twin --lead 5 --drive-candidate $K
$PY -W ignore -m twin.video_decision --part paired --case $CASE --out $OUT || exit 1
grep "twin_demo:" data/twin_demo.log | grep -v "vehicles on screen" > $OUT/paired_twin.log
stop_twin
$PY twin/video_decision_cards.py || exit 1
cd data/video/v2 && mkdir -p seg
enc="-c:v libx264 -pix_fmt yuv420p -r 24 -crf 19 -an -loglevel error -y"
rm -f seg/*.mp4
ffmpeg -loop 1 -t 3.5 -i cards/title.png -vf "fade=in:0:12,fade=out:st=3:d=0.5" $enc seg/00_title.mp4
for d in frames/0*/; do n=$(basename $d); ffmpeg -framerate 24 -i $d/%05d.png $enc seg/$n.mp4; done
ffmpeg -loop 1 -t 9 -i cards/result.png -vf "fade=in:0:12,fade=out:st=8.4:d=0.6" $enc seg/99_result.mp4
(cd seg && ls *.mp4 | sed "s/^/file '/; s/$/'/" > list.txt)
ffmpeg -f concat -safe 0 -i seg/list.txt -c copy -loglevel error -y retina_twin_decision.mp4
echo "retina_twin_decision.mp4 $(ffprobe -v error -show_entries format=duration -of csv=p=0 retina_twin_decision.mp4) s"
