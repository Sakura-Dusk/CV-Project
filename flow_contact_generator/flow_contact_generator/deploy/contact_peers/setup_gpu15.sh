#!/usr/bin/env bash
# Build the pinned upstream BIT* CLI on the Linux client; run all planning and inference on gpu15.
set -euo pipefail
root=/NAS2020/Datasets/DMGroup/bojuzhang/pusht_contact_peers
here=$(cd "$(dirname "$0")" && pwd)
opts=(-o UpdateHostKeys=no -o ConnectTimeout=15)
expected=718b99f0188eaedec5d445ec9d8f13461eb19c22b2219ce6057f93ef2ee3fee8
if ssh "${opts[@]}" gpu15 "test -x '$root/assets/plan' && test -f '$root/src/yuan/RHP_OCP/network/model.py' && cd '$root/assets' && echo '$expected  model_100/checkpoint_epoch_149.pth' | sha256sum -c -"; then
    exit 0
fi
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$work"
fetch() { curl --fail --location --retry 3 --connect-timeout 20 --output "$2" "$1"; }
fetch https://codeload.github.com/YZY14606/Receding-Horizon-Pushing/tar.gz/785d21b05a9b58fc332862e88b2951e2c7769dd5 yuan.tar.gz
fetch https://codeload.github.com/YZY14606/new_object_planner/tar.gz/8cca82f059afc858b0a7f8732f4c0d860cfe117c source.tar.gz
fetch https://codeload.github.com/xtensor-stack/xsimd/tar.gz/refs/tags/8.1.0 xsimd.tar.gz
fetch 'https://drive.usercontent.google.com/download?id=1ara1oUzSgnV7qswTbP0idwTW_PHUY-vQ&export=download&confirm=t' yuan.zip
sha256sum -c <<'HASH'
b040ad93bd8d4176354549f38942286eedd56d2f174ffedfcc75ba3a8d9715d9  yuan.tar.gz
d2e482fe981e49e6ccbae9d66988555f7472a19af6c49af2869ad6caf0a1a2c5  source.tar.gz
d52551360d37709675237d2a0418e28f70995b5b7cdad7c674626bcfbbf48328  xsimd.tar.gz
56eca1d0b827c54ac5fc3d079d07d8ea2eb366ec835ba0d01e3866f196483cd6  yuan.zip
HASH
mkdir planner
tar -xzf source.tar.gz -C planner --strip-components=1
tar -xzf xsimd.tar.gz
g++ -std=c++17 -O2 -static -I /usr/include/eigen3 -I planner/include -I xsimd-8.1.0/include "$here/bitstar.cpp" -o plan
ssh "${opts[@]}" gpu15 "mkdir -p '$root/assets' '$root/src/yuan' '$root/runs'"
scp -q "${opts[@]}" plan source.tar.gz yuan.tar.gz yuan.zip "gpu15:$root/assets/"
ssh "${opts[@]}" gpu15 "cd '$root' && tar -xzf assets/yuan.tar.gz -C src/yuan --strip-components=1 && python3 -m zipfile -e assets/yuan.zip assets && cd assets && echo '$expected  model_100/checkpoint_epoch_149.pth' | sha256sum -c -"
