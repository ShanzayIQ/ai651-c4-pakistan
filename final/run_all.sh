#!/usr/bin/env bash
# Final experiments in priority order. Run from the repo root with the c4 env active and C4_DATA set:
#     bash final/run_all.sh check      # 1. environment, tests, 1-epoch smoke runs (~5 min)
#     bash final/run_all.sh export     # 2. raw AIFS/IFS, baselines, U-Net predictions (CPU, ~15-30 min)
#     bash final/run_all.sh temp       # 3. GNN temperature: 2 settings x 3 seeds
#     bash final/run_all.sh rain       # 4. GNN rain: chosen loss x 3 seeds + MSE
#     bash final/run_all.sh dist       # 5. GNN rain, quantile head (distributional) x 3 seeds
#     bash final/run_all.sh compare    # 6. score everything (temperature vs ERA5; rain vs ERA5 and IMERG)
#     bash final/run_all.sh extra      # 7. optional: k = 16 sensitivity
# Every step logs to $C4_DATA/final_logs/<step>.log; a failed run is reported and the next one starts.
set -u
cd "$(dirname "$0")/.."
: "${C4_DATA:?set C4_DATA to the data folder first}"
LOGDIR="$C4_DATA/final_logs"; mkdir -p "$LOGDIR"
DEV="${DEVICE:-auto}"

run() {   # run <logname> <command...>
  local name="$1"; shift
  echo "===== $(date '+%F %T')  $*" | tee -a "$LOGDIR/$name.log"
  if "$@" >> "$LOGDIR/$name.log" 2>&1; then echo "done: $*"; else echo "FAILED: $*  (see $LOGDIR/$name.log)"; fi
}

case "${1:-}" in
  check)
    python final/env_check.py | tee "$LOGDIR/env_check.log"
    run tests python -m pytest -q final/tests src/c4/tests
    run smoke python final/train_gnn.py --variable temperature --inputs aifs+ifs --epochs 1 --limit 64 --device "$DEV"
    run smoke python final/train_gnn.py --variable rain --epochs 1 --limit 64 --device "$DEV"
    run smoke python final/train_gnn.py --variable rain --head quantile --epochs 1 --limit 64 --device "$DEV"
    ;;
  export)
    run export python final/export_existing.py --variable temperature
    run export python final/export_existing.py --variable rain
    ;;
  temp)
    for s in 0 1 2; do
      run temp python final/train_gnn.py --variable temperature --inputs aifs+ifs --seed $s --device "$DEV"
      run temp python final/train_gnn.py --variable temperature --seed $s --device "$DEV"
    done
    ;;
  rain)
    for s in 0 1 2; do
      run rain python final/train_gnn.py --variable rain --seed $s --device "$DEV"
    done
    run rain python final/train_gnn.py --variable rain --loss mse --weighting none --device "$DEV"
    ;;
  dist)
    for s in 0 1 2; do
      run dist python final/train_gnn.py --variable rain --head quantile --seed $s --device "$DEV"
    done
    ;;
  compare)
    run compare python final/compare.py --variable temperature
    run compare python final/compare.py --variable rain --obs era5
    run compare python final/compare.py --variable rain --obs imerg
    ;;
  extra)
    run extra python final/train_gnn.py --variable temperature --inputs aifs+ifs --k 16 --device "$DEV"
    run extra python final/train_gnn.py --variable rain --k 16 --device "$DEV"
    ;;
  *) echo "usage: bash final/run_all.sh {check|export|temp|rain|dist|compare|extra}"; exit 1 ;;
esac
