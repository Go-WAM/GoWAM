#!/usr/bin/env bash
set -euo pipefail
bench_name=$1; task_name=$2; ckpt_name=$3; env_cfg_type=$4; action_type=$5
seed=$6; policy_gpu_id=$7; policy_env=$8; port=$9; host=${10:-localhost}
POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_ROOT="$(cd "${POLICY_DIR}/../../.." && pwd)"
RELEASE_ROOT="${GOWAM_ROBODOJO_ROOT:?Set GOWAM_ROBODOJO_ROOT to GoWAM/robodojo}"
if [[ -x "${policy_env}/bin/python" && ! -d "${policy_env}/conda-meta" ]]; then
    export PATH="${policy_env}/bin:${PATH}"
else
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${policy_env}"
fi
exec env CUDA_VISIBLE_DEVICES="${policy_gpu_id}" \
    PYTHONPATH="${RELEASE_ROOT}/src:${BENCH_ROOT}:${BENCH_ROOT}/XPolicyLab" \
    python "${POLICY_DIR}/serve.py" \
    "${bench_name}" "${task_name}" "${ckpt_name}" "${env_cfg_type}" \
    "${action_type}" "${seed}" "${port}" "${host}"
