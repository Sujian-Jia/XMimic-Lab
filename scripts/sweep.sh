set -eo pipefail
run=$(realpath -e "$1")
[[ "$run" == "$R/runs/train600-"* && ( "$2" == 1 || "$2" == 4 ) && "$3" =~ ^(1|2|3|4|6|12)$ ]]
(cd "$run" && sha256sum -c weights.sha256)
sha256sum -c --quiet tools/data_sha256.txt
d=$(mktemp -d "$run/sweep-r$2-XXXXXXXX")
echo "$d"
for i in {50..600..50}; do
    p=$(printf '%s/ckpt_%06d.npz' "$run" "$i")
    test -f "$p"
    ln -s "$p" "$d/"
done
python "$R/scripts/monitor.py" "$d" "$R/eval/bin/python" -m xmimic.evaluate "$d" --reps "$2" --group "$3" 2>&1 | tee "$d/eval.log"
python "$R/scripts/rank.py" "$d" "$2" | tee "$d/ranking.txt"
echo "$d" > "$run/latest-r$2"
