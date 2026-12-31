#!/usr/bin/env bash
# CPU integration test, no network access after fetch_go2.py.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
run=${1:-runs/smoke}
python=${PYTHON:-python}
mkdir -p "$(dirname "$run")"
mkdir "$run"
"$python" test_pipeline.py
"$python" test_go2.py
"$python" sysid.py
sc() {
    "$python" supermimic/scripts/train.py "Unitree-Go2-SuperMimic-$1" --device cpu --num-envs "$2" --max-iterations "$3" --save-interval "$3" --log-root "$run/$1-$3" "${@:4}"
}
sc Flat 8 3 --task-config configs/cpu.json
parents=("$run"/Flat-3/*/*/model_3.pt)
sc Flat 8 4 --resume "${parents[0]}" --continue-run True
sc Rough 64 1 --task-config configs/cpu.json
ckpts=("$run"/Flat-4/*/*/model_4.pt)
"$python" go2.py --sc "${ckpts[0]}" --out "$run/joint"
"$python" go2.py --sc "${ckpts[0]}" --resume "$run/joint/sr_1.pt" --surface mixed --out "$run/continued"
"$python" evaluate.py --sc "${ckpts[0]}" --run "$run/joint" --surface stairs --test 2 --out "$run/stairs.json"
