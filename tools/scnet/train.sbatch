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
# Some nodes have a full system /tmp despite free space in the project.
# Bash here-documents and the training subprocesses share this private job directory.
export TMPDIR="$job/tmp"
mkdir "$TMPDIR"
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module purge
module load compiler/dtk/26.10 mpi/openmpi/5.0.3/gcc-8.5.0/shca
set -u
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PHELREN_FORECAST_GRAPH="${PHELREN_FORECAST_GRAPH:-1}"
# Leave capacity for gzip decoding, joining the feature chunks and host copies.
cpus=${SLURM_CPUS_PER_TASK:-1}
export PHELREN_PACK_WORKERS="${PHELREN_PACK_WORKERS:-$((cpus > 2 ? cpus - 2 : 1))}"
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
    stage=${2:?supply opening, draft, decks, draft-review, draft-menu, shortlist, exchange, battle, positions, refine, response or timing}
    seed=${3:?supply the first unused seed}
    count=${4:?supply the number of original games}
    [[ $seed =~ ^[0-9]+$ && $count =~ ^[1-9][0-9]*$ ]]
    refit=${5:-}
    [[ -z $refit || $refit =~ ^[1-9][0-9]*$ ]]
    init=opening.pt
    trainer=improve
    rollout=()
    outputs=(trials.json trials.jsonl.gz)
    case "$stage" in
        opening) fit=(--context --caution .55) ;;
        draft) rollout=(--sites 4); fit=(--draft-targets cards --ridge 96 --caution .75) ;;
        decks|shortlist|draft-review|draft-menu)
            stage=draft
            rollout=(--align-draft --record-positions)
            if [[ $2 == draft-menu ]]; then
                rollout+=(--contrast draft_menu)
            else
                rollout+=(--sites 5)
            fi
            if [[ $2 == shortlist ]]; then
                rollout+=(--uniform-sites --close-margin 6)
            fi
            if [[ $2 == draft-review || $2 == draft-menu ]]; then
                trainer=draft_forecast
                rollout+=(--uniform-sites)
                fit=(--positions "$job/trials.positions.gz" --blend 14 9)
            else
                fit=(--positions "$job/trials.positions.gz" --position-weight .72 --draft-targets budget --ridge 96 --caution .75)
            fi
            outputs+=(trials.positions.gz) ;;
        exchange)
            stage=mulligan
            trainer=exchange
            rollout=(--sites 8 --contrast exchange --record-positions)
            fit=(--positions "$job/trials.positions.gz" --prior-weight 1)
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
        refine|response|timing)
            init=battle.pt
            rollout=(--sites 5 --record-positions)
            fit=(--positions "$job/trials.positions.gz")
            outputs+=(trials.positions.gz)
            if [[ $stage == refine ]]; then
                trainer=rank
                rollout+=(--close-margin 5.5)
                fit+=(--prior-weight .65 --ridge 480 --threshold .012)
            elif [[ $stage == timing ]]; then
                trainer=timing
                rollout+=(--uniform-sites --contrast end_turn --contrast-rate .42)
                fit+=(--forecast-cache "$job/estimates")
            else
                trainer=guard
                rollout+=(--contrast response)
            fi
            stage=battle ;;
        *) echo "Unsupported stage $stage" >&2; exit 2 ;;
    esac
    if [[ $trainer == improve ]]; then
        [[ -f cache/manifest.json ]] || { echo "This stage needs a rehearsal cache" >&2; exit 2; }
        fit+=(--cache cache --seed "$seed")
        # Confirm the weighted embedding kernel before collecting thousands of games.
        "$py" -m p3.probe --cache cache --device cuda --steps 1
    fi
    if [[ -n $refit ]]; then
        source_job="$root/runs/$refit"
        # Copy only the non-executable training inputs. Verify in this new
        # directory and leave all original results untouched.
        for file in "${outputs[@]}"; do
            cp "$source_job/$file" "$job/$file"
        done
        (cd "$job" && sha256sum "${outputs[@]}" | cmp - "$source_job/ROLLOUTS.sha256")
    fi
    if [[ $stage == battle || $stage == mulligan || -n $refit ]]; then
        "$py" - "$trainer" "$2" "$stage" "$seed" "$count" "$refit" "$job" <<'PY'
import json
import sys
from pathlib import Path
from p3.model import StagedPolicy, load_policy

trainer, mode, stage, seed, count, refit, job = sys.argv[1:]
battle = load_policy("battle.pt")
if stage == "battle" and bool(battle.tactics) != (trainer != "improve"):
    raise SystemExit("Use refine, response or timing for tactical weights, battle or positions for plain weights.")
if mode in ("refine", "timing") and battle.ranker.timing is not None:
    raise SystemExit("Refine and timing require the tactical policy before end-turn adjustment.")
opening = load_policy("opening.pt") if refit or stage == "mulligan" else None
if stage == "mulligan" and (opening.composer is None or opening.composer.exchange is None):
    raise SystemExit("Exchange refresh requires an opening checkpoint with exchange weights.")
if refit:
    model = StagedPolicy(opening, battle)
    info = json.loads((Path(job) / "trials.json").read_bytes())
    expected = dict(seed=int(seed), next_seed=int(seed) + int(count), stage=stage, fingerprint=model.fingerprint,
                    sites={"opening": 1, "draft": 4, "battle": 4, "draft-menu": 1, "exchange": 8}.get(mode, 5),
                    uniform_sites=mode in ("timing", "shortlist", "draft-review", "draft-menu"),
                    contrast_rate=.42 if mode == "timing" else 1.,
                    policies=["greedy:" + model.digest] * 2,
                    contrast={"timing": "end_turn", "response": "response", "draft-menu": "draft_menu", "exchange": "exchange"}.get(mode),
                    record_positions=mode in ("decks", "shortlist", "draft-review", "draft-menu", "exchange", "positions", "refine", "response", "timing"),
                    align_draft=mode in ("decks", "shortlist", "draft-review", "draft-menu"),
                    followup_margin=4 if mode == "battle" else None,
                    close_margin={"battle": 2.5, "positions": 3, "refine": 5.5, "shortlist": 6}.get(mode))
    for key, value in expected.items():
        if info.get(key, False if isinstance(value, bool) else None) != value:
            raise SystemExit(f"Source job {refit} has incompatible {key}")
    print(f"Refitting job {refit} from {info['compared']} comparisons")
PY
    fi
    if [[ -z $refit ]]; then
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
    fi
    # A failed accelerator run must not invalidate completed simulation data.
    (cd "$job" && sha256sum "${outputs[@]}" > ROLLOUTS.sha256)
    artifact=candidate.pt
    if [[ $trainer == draft_forecast ]]; then artifact=gains.jsonl.gz; fi
    "$py" -m "p3.$trainer" "$job/trials.jsonl.gz" --init "$init" --device cuda \
        --output "$job/$artifact" "${fit[@]}" | tee "$job/training.json"
    cd "$job"
    if [[ $trainer == timing ]]; then
        sha256sum estimates/*.npz | tee ESTIMATES.sha256
    fi
    sha256sum "${outputs[@]}" training.json "$artifact" | tee SHA256SUMS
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
