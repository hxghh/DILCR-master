#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
mode=${1:-smoke}
case "$mode" in
  smoke) datasets=(InHouse); seeds=(0); extra=(--pre 2 --epochs 3 --refresh 1);;
  pilot) datasets=(InHouse); seeds=(0); extra=(--pre 50 --epochs 100 --refresh 5);;
  main) datasets=(InHouse 10X10k); seeds=(0 1 2 3 4); extra=(--pre 50 --epochs 100 --refresh 5);;
  *) echo "usage: bash run.sh smoke|pilot|main"; exit 2;;
esac
tag=${2:-$mode}
python download.py
python prepare.py
for ds in "${datasets[@]}"; do
  if [[ "$ds" == InHouse ]]; then k=6; else k=7; fi
  for seed in "${seeds[@]}"; do
    for g in B0 B1 B2 B3; do
      dest="results/$tag/$ds/$g/seed_$seed"
      if [[ -f "$dest/prediction.npz" ]]; then echo "Skip completed $dest"; continue; fi
      if [[ -d "$dest" ]]; then echo "Incomplete run $dest. Move it aside or use a new tag."; exit 1; fi
      python -u train.py --dataset "$ds" --k "$k" --group "$g" --seed "$seed" --tag "$tag" "${extra[@]}"
    done
  done
done
python evaluate.py --tag "$tag" --robust
