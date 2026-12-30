set -eo pipefail
cd xmimic
mkdir -p data/lafan1_g1 assets/g1/assets/meshes
fetch() {
  local hash=$1 f=$2 src
  echo "$hash  $f" | sha256sum -c --status 2>/dev/null && return 0
  case "$f" in data/*) src=g1;; *) src=robot_description/g1/meshes;; esac
  curl -fsSL --max-time 100 --retry 3 "https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/resolve/main/$src/${f##*/}" -o "$f.part" && echo "$hash  $f.part" | sha256sum -c - && mv "$f.part" "$f"
}
export -f fetch
xargs -P6 -n2 bash -c 'fetch "$@"' _ < tools/data_sha256.txt
sha256sum -c --quiet tools/data_sha256.txt
