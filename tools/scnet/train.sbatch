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
if [[ -f gtn-server ]]; then
    stage=${2:?supply opening, draft, decks, battle, positions, refine or response}
    seed=${3:?supply the first unused seed}
    count=${4:?supply the number of original games}
    [[ $seed =~ ^[0-9]+$ && $count =~ ^[1-9][0-9]*$ ]]
    init=opening.pt
    trainer=improve
    rollout=()
    outputs=(trials.json trials.jsonl.gz)
    case "$stage" in
        opening) fit=(--context --caution .55) ;;
        draft) rollout=(--sites 4); fit=(--draft-targets cards --ridge 96 --caution .75) ;;
        decks)
            stage=draft
            rollout=(--sites 5 --align-draft --record-positions)
            fit=(--positions "$job/trials.positions.gz" --position-weight .72 --draft-targets budget --ridge 96 --caution .75)
            outputs+=(trials.positions.gz) ;;
        battle)
            init=battle.pt
            rollout=(--sites 4 --close-margin 2.5 --followup-margin 4)
            fit=(--context --caution .35) ;;
        positions)
            stage=battle
            init=battle.pt
            rollout=(--sites 5 --close-margin 3 --record-positions)
            fit=(--positions "$job/trials.positions.gz" --position-weight .65 --preference-weight 5 --epochs 4 --lr .0006)
            outputs+=(trials.positions.gz) ;;
        refine|response)
            init=battle.pt
            rollout=(--sites 5 --record-positions)
            fit=(--positions "$job/trials.positions.gz")
            outputs+=(trials.positions.gz)
            if [[ $stage == refine ]]; then
                trainer=rank
                rollout+=(--close-margin 5.5)
                fit+=(--prior-weight .65 --ridge 480 --threshold .012)
            else
                trainer=guard
                rollout+=(--contrast response)
            fi
            stage=battle ;;
        *) echo "Unsupported stage $stage" >&2; exit 2 ;;
    esac
    if [[ $trainer == improve ]]; then
        fit+=(--cache cache --seed "$seed")
    fi
    # Reject incompatible battle checkpoints before spending a job on rollouts.
    if [[ $stage == battle ]]; then
        "$py" - "$trainer" <<'PY'
import sys
from p3.model import load_policy
if bool(load_policy("battle.pt").tactics) != (sys.argv[1] != "improve"):
    raise SystemExit("Use refine or response for tactical weights, battle or positions for plain weights.")
PY
    fi
    # Unzipping on another host can drop the executable bit. Keep the
    # verified release read-only and give just this job its own executable.
    install -m 700 gtn-server "$job/gtn-server"
    policy='opening.pt|battle.pt'
    "$py" -m p3.trials --game "$job" --engine "$job/gtn-server" \
        --vanilla "Vanilla Cards.gtnmod" --public-key public.pem \
        --stage "$stage" --seed "$seed" --trials "$count" --processes "${SLURM_CPUS_PER_TASK:?}" \
        --policy-a "$policy" --policy-b "$policy" "${rollout[@]}" \
        --output "$job/trials.jsonl.gz" | tee "$job/trials.json"
    echo "Rollouts complete $(date -Is)"
    # A failed accelerator run must not invalidate completed simulation data.
    (cd "$job" && sha256sum "${outputs[@]}" > ROLLOUTS.sha256)
    "$py" -m "p3.$trainer" "$job/trials.jsonl.gz" --init "$init" --device cuda \
        --output "$job/candidate.pt" "${fit[@]}" | tee "$job/training.json"
    cd "$job"
    sha256sum "${outputs[@]}" training.json candidate.pt | tee SHA256SUMS
    echo "Finish $(date -Is)"
    exit 0
fi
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
