#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
mode=${1:-pilot}
tag=${2:-main}
case "$mode" in
  pilot) datasets=(InHouse); seeds=(0);;
  main|report) datasets=(InHouse 10X10k); seeds=(0 1 2 3 4);;
  *) echo "usage: bash b4/run_b4.sh pilot|main|report [tag]"; exit 2;;
esac
python test_b4.py
for ds in "${datasets[@]}"; do
  for f in features.npz labels.csv; do
    [[ -f "../data/processed/$ds/$f" ]] || { echo "Missing $ds/$f"; exit 1; }
  done
  for seed in "${seeds[@]}"; do
    for g in B0 B1 B2 B3; do
      for f in config.json prediction.npz joint.pt; do
        file="../results/main/$ds/$g/seed_$seed/$f"
        [[ -f "$file" ]] || { echo "Missing $file"; exit 1; }
      done
    done
  done
done
if [[ "$mode" != report ]]; then
  for ds in "${datasets[@]}"; do
    if [[ "$ds" == InHouse ]]; then k=6; else k=7; fi
    for seed in "${seeds[@]}"; do
      python -u train_b4.py --dataset "$ds" --k "$k" --seed "$seed" --tag "$tag" --device cpu --cons 0.05
    done
  done
fi
if [[ "$mode" == pilot ]]; then
  python -u compare.py --tag "$tag" --pilot
else
  python -u compare.py --tag "$tag"
fi
