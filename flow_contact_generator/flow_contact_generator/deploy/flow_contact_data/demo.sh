#!/usr/bin/env bash
# Run a small pilot on gpu15, in a new directory for each invocation.
set -euo pipefail
out=${1:?Usage: bash deploy/flow_contact_data/demo.sh NEW_LOCAL_OUT [--samples N --seed S | --start X Y A --goal X Y A]}
shift
root=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p -- "$(dirname "$out")"
mkdir -- "$out"
host=gpu15
opts=(-o BatchMode=yes -o UpdateHostKeys=no -o ConnectTimeout=15 -o ServerAliveInterval=15)
base=/NAS2020/Datasets/DMGroup/bojuzhang/pusht_flow_contact_data
job=$(ssh "${opts[@]}" "$host" "mkdir -p '$base' && mktemp -d '$base/pilot.XXXXXXXX'")
echo "Remote run: $host:$job"
tar -C "$root" -czf - clients/flow_contact_data/{collect.py,scores.py,score_study.py,demo.py,viewer.html,check_stroke.py} clients/contact_peers/yuan_rollout.py \
    picture_flow/{__init__,core,trajectory}.py | ssh "${opts[@]}" "$host" "tar xzf - -C '$job'"
args=''
if (($#)); then printf -v args ' %q' "$@"; fi
ssh "${opts[@]}" "$host" "set -e; cd '$job'; source /NAS2020/Datasets/DMGroup/bojuzhang/pusht_visual_planners/env.sh
    export MPLCONFIGDIR=\"\$PWD/.mpl\"
    \"\$PLANNERS_PY\" -u clients/flow_contact_data/collect.py --out data $args
    \"\$PLANNERS_PY\" -u clients/flow_contact_data/score_study.py data
    \"\$PLANNERS_PY\" -u clients/flow_contact_data/demo.py data
    cd data && find . -type f -print0 | sort -z | xargs -0 sha256sum > ../SHA256SUMS"
python3 "$root/deploy/flow_contact_data/fetch_training.py" "${job##*/}" "$out"
echo "Server demo: $host:$job/data/demo.html"
