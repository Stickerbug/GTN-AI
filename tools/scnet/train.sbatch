#!/bin/bash
#SBATCH --job-name=phelren3
#SBATCH --partition=hx1hdtest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=dcu:1
#SBATCH --time=00:05:00
#SBATCH --no-requeue
#SBATCH --output=runs/%x-%j.log

set -eo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?submit via sbatch}"
root=$PWD
job="$root/runs/${SLURM_JOB_ID:?}"
mkdir "$job"
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module purge
module load compiler/dtk/26.10 mpi/openmpi/5.0.3/gcc-8.5.0/shca
set -u
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONPATH PYTHONHOME
py="$root/env-dtk2610/bin/python"
if [[ ! -x "$py" ]]; then
    py=/public/software/VersionHub/software/python/3.12.16/bin/python3.12
    export PYTHONPATH="$root/env-dtk2610/lib/python3.12/site-packages"
fi
cd "${1:?expected extracted training bundle}"
echo "Start $(date -Is) job=$SLURM_JOB_ID queue=$SLURM_JOB_PARTITION"
echo "Visible devices HIP=${HIP_VISIBLE_DEVICES:-unset} ROCR=${ROCR_VISIBLE_DEVICES:-unset} CUDA=${CUDA_VISIBLE_DEVICES:-unset}"
sha256sum --quiet -c SHA256SUMS
# Reuse one interpreter and DCU context. Avoid importing torch from the
# shared filesystem three times for a short run.
"$py" - "$job/candidate.pt" <<'PYTHON'
import sys
from pathlib import Path
from time import monotonic

started = monotonic()
checkpoint = sys.argv[1]
import torch
from p3 import probe, train

print('torch', torch.__version__, 'HIP', torch.version.hip, 'devices', torch.cuda.device_count())
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise SystemExit("Expected one visible DCU. Check the job allocation and DTK.")
print('device', torch.cuda.get_device_name())
common = ['--cache', 'cache', '--device', 'cuda', '--batch-size', '256']
sys.argv = ['p3.probe', *common, '--steps', '20']
probe.main()
before = monotonic()
objective = ['--objective', 'ppo', '--init', 'init.pt'] if Path('init.pt').exists() else ['--objective', 'imitate']
sys.argv = ['p3.train', *common, *objective, '--epochs', '1', '--output', checkpoint]
train.main()
print(f"setup_and_probe_seconds={before - started:.3f} train_seconds={monotonic() - before:.3f}")
PYTHON
cd "$job"
sha256sum candidate.pt | tee SHA256SUMS
echo "Finish $(date -Is)"
