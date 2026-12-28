#!/usr/bin/env bash
set -euo pipefail
if [[ $0 == */* ]]; then cd -- "${0%/*}"; fi
device=cpu
plugin=${PLUGIN:-}
backend=${BACKEND:-}
smi_cmd=${BENCH_SMI_CMD:-}
precision=${PRECISION:-bf16}
if [[ $# -gt 0 && $1 != --* ]]; then device=$1; shift; fi
while [[ $# -gt 0 ]]; do
  case "$1" in
    --device) device=$2 ;;
    --plugin) plugin=$2 ;;
    --backend) backend=$2 ;;
    --smi-cmd) smi_cmd=$2 ;;
    --precision) precision=$2 ;;
    -h|--help) echo "smoke.sh [--device TYPE] [--plugin MODULE] [--backend NAME] [--smi-cmd CMD] [--precision fp32|bf16]"; exit 0 ;;
    *) echo "Unknown option $1" >&2; exit 2 ;;
  esac
  shift 2
done
python=${PYTHON:-python3}
ranks=${NPROC:-1}
if ! [[ "$ranks" =~ ^[1-9][0-9]*$ ]]; then echo 'NPROC must be a positive integer' >&2; exit 2; fi
data=data/fixture.npz
if [[ -n "${RUN_DIR:-}" ]]; then
  out=$RUN_DIR
  if [[ $out = */* ]]; then mkdir -p "${out%/*}"; fi
  mkdir "$out" || { echo "Choose a new RUN_DIR for each test." >&2; exit 1; }
else
  mkdir -p runs
  out=$(mktemp -d "runs/cluster-${ranks}-XXXXXX")
fi
echo "Run directory: $out"
common=(--data "$data" --device "$device" --precision "$precision")
if [[ -n "$plugin" ]]; then common+=(--plugin "$plugin"); fi
if [[ -n "$backend" ]]; then common+=(--backend "$backend"); fi
if [[ -n "$smi_cmd" ]]; then common+=(--smi-cmd "$smi_cmd"); fi
launcher=("$python")
if [[ "$ranks" != 1 ]]; then
  launcher+=(-m torch.distributed.run --standalone "--nproc-per-node=$ranks")
fi
batch_args=()
if [[ -n "${MICRO_GROUPS:-}" ]]; then batch_args+=(--micro-groups "$MICRO_GROUPS"); fi
if [[ -n "${ACCUM:-}" ]]; then batch_args+=(--accum "$ACCUM"); fi
"${launcher[@]}" train.py "${common[@]}" \
    --output "$out/checkpoint.pt" --steps "${TRAIN_STEPS:-3}" ${batch_args[@]+"${batch_args[@]}"} \
    --warmup "${WARMUP:-1000}" 2>&1 | tee "$out/train.log"
"$python" infer.py "${common[@]}" --checkpoint "$out/checkpoint.pt" --steps "${INFER_STEPS:-4}" \
    --output "$out/predictions.npz" 2>&1 | tee "$out/infer.log"
"$python" evaluate.py --data "$data" --predictions "$out/predictions.npz" \
    --output "$out/metrics.json" 2>&1 | tee "$out/eval.log"
"$python" check_run.py "$out" --data "$data" 2>&1 | tee "$out/check_run.log"
"$python" verify.py "${common[@]}" 2>&1 | tee "$out/numeric.log"
