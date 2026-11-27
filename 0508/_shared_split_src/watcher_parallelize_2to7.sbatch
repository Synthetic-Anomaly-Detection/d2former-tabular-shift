#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=std_watcher2
#SBATCH --output=/path/to/repo/0508/_shared_split_src/watcher_logs/watcher2_%j.out
#SBATCH --error=/path/to/repo/0508/_shared_split_src/watcher_logs/watcher2_%j.err
#SBATCH --time=71:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G

# Replaces watcher 17481450 (cancelled -- its Phase 3 would have treated
# the deliberate cancellation of held indices 2-7 as a failure and
# auto-resubmitted them, racing against this script's own resubmission).
#
# Task 1 (17490634_1, CICDDoS2019 plain-DistilBERT) is left running
# untouched. Task 0 already COMPLETED. Indices 2-7 of array 17490634 are
# currently HELD (JobHeldUser, applied before this watcher was written).
#
# This job:
#   Phase A: waits for 17490634_1 to reach a terminal state.
#   Phase B: if it COMPLETED, verifies its eval output exists, cancels
#            the held indices 2-7 and the stale-dependency collector
#            17490635, resubmits indices 2-7 as a NEW array with %6
#            concurrency, and submits a NEW collector gated on it.
#            If task 1 did NOT complete successfully, this job STOPS and
#            reports -- it does not guess a recovery action.
#   Phase C: monitors the new array's per-index terminal states, same
#            failure/resubmission logic as the previous watcher (adapted
#            to the new job ID and the 2-7 index set), self-chaining if
#            its own time budget runs out first.

set -uo pipefail
# Single deadline for this whole invocation, computed once here (not
# per-phase) so Phase A and Phase C share one clock tied to the job's
# actual start -- fixes the gap where Phase C used to compute its own
# fresh now+70h if it began partway through an invocation that had
# already spent part of its 71h SBATCH budget in Phase A.
_deadline=$(( $(date +%s) + 70*3600 ))
BASE=/path/to/repo/0508
SSRC=$BASE/_shared_split_src
STATE=$SSRC/watcher_logs/state2.env
ARRAY_SCRIPT=$SSRC/run_distilbert_plain_and_tinyseed_array.sbatch
COLLECT_SCRIPT=$SSRC/run_collect_final_25cell.sbatch
THIS_SCRIPT=$SSRC/watcher_parallelize_2to7.sbatch
OLD_ARRAY=17490634
OLD_COLLECT=17490635
mkdir -p "$SSRC/watcher_logs"

log() { echo "[$(date -Is)] $*"; }

NEW_ARRAY_JOBID=""
NEW_COLLECT_JOBID=""
if [ -f "$STATE" ]; then
    source "$STATE"
    log "loaded prior state: NEW_ARRAY_JOBID=${NEW_ARRAY_JOBID:-<unset>} NEW_COLLECT_JOBID=${NEW_COLLECT_JOBID:-<unset>}"
fi

if [ -z "$NEW_ARRAY_JOBID" ]; then
    log "Phase A: waiting for ${OLD_ARRAY}_1 (CICDDoS2019 plain-DistilBERT) to reach a terminal state."
    while true; do
        state=$(sacct -j "${OLD_ARRAY}_1" --format=State%20 -X -n -P 2>/dev/null | head -1 | xargs)
        case "$state" in
            COMPLETED) log "task 1 COMPLETED."; break ;;
            FAILED|TIMEOUT|NODE_FAIL|OUT_OF_MEMORY|CANCELLED*)
                log "[ALERT] task 1 ended in state '$state', NOT COMPLETED."
                log "[ALERT] Stopping here rather than guessing a recovery action -- held indices"
                log "[ALERT] 2-7 remain held, old collector $OLD_COLLECT remains pending, nothing"
                log "[ALERT] cancelled or resubmitted. Human review needed."
                exit 1
                ;;
            *) : ;;  # RUNNING/PENDING -- keep waiting
        esac
        if [ "$(date +%s)" -ge "$_deadline" ]; then
            log "Phase A not done within this invocation's time budget; self-chaining."
            NEXT=$(sbatch --parsable --dependency=afterany:${SLURM_JOB_ID} "$THIS_SCRIPT")
            log "submitted continuation: $NEXT"
            exit 0
        fi
        sleep 60
    done

    log "Verifying task 1's standardized evaluation output exists."
    EVAL_OUT="$BASE/CICDDoS2019/Detector/Bert-based/CIC_DistilBERT_plain_standardized/final_eval_bert_standardized/final_eval_summary.csv"
    if [ ! -s "$EVAL_OUT" ]; then
        log "[ALERT] task 1 COMPLETED but expected eval output is missing/empty: $EVAL_OUT"
        log "[ALERT] Stopping here. Held indices 2-7 remain held; nothing cancelled or resubmitted."
        exit 1
    fi
    log "Confirmed: $EVAL_OUT exists ($(wc -l < "$EVAL_OUT") lines)."

    log "Phase B: cancelling held indices 2-7 of array $OLD_ARRAY."
    scancel "${OLD_ARRAY}_2" "${OLD_ARRAY}_3" "${OLD_ARRAY}_4" "${OLD_ARRAY}_5" "${OLD_ARRAY}_6" "${OLD_ARRAY}_7"
    log "cancel command exit: $?"

    log "Cancelling stale-dependency collector $OLD_COLLECT (its afterok:$OLD_ARRAY dependency is now unsatisfiable -- indices 2-7 will show CANCELLED)."
    scancel "$OLD_COLLECT"
    log "cancel command exit: $?"

    sleep 5
    log "Post-cancellation queue state:"
    squeue -u "$USER" 2>&1 | tee -a /dev/stderr

    log "Resubmitting indices 2-7 as a new array with %6 concurrency."
    NEW_ARRAY_JOBID=$(sbatch --parsable --array=2-7%6 "$ARRAY_SCRIPT")
    log "NEW_ARRAY_JOBID=$NEW_ARRAY_JOBID  (command: sbatch --array=2-7%6 $ARRAY_SCRIPT)"

    NEW_COLLECT_JOBID=$(sbatch --parsable --dependency=afterok:${NEW_ARRAY_JOBID} "$COLLECT_SCRIPT")
    log "NEW_COLLECT_JOBID=$NEW_COLLECT_JOBID  (command: sbatch --dependency=afterok:${NEW_ARRAY_JOBID} $COLLECT_SCRIPT)"
    log "This collector still verifies all 25 cells (its logic is unchanged -- it reads"
    log "final_eval_summary.csv per cell regardless of which job produced it), including"
    log "the outputs already completed by tasks 0 and 1 under the OLD array's directories."

    { echo "NEW_ARRAY_JOBID=$NEW_ARRAY_JOBID"; echo "NEW_COLLECT_JOBID=$NEW_COLLECT_JOBID"; } > "$STATE"

    log "Post-submission queue state:"
    squeue -u "$USER" 2>&1 | tee -a /dev/stderr
fi

log "Phase C: monitoring array $NEW_ARRAY_JOBID (indices 2-7) for per-task failures."
TRACK_STATE=$SSRC/watcher_logs/track_state2.env
declare -A TRACK_JOBID
declare -A TRACK_IS_ARRAY
_any_resubmission=0
INDICES="2 3 4 5 6 7"
if [ -f "$TRACK_STATE" ]; then
    log "loading persisted per-task tracking state from a prior (self-chained) invocation"
    source "$TRACK_STATE"
else
    for i in $INDICES; do
        TRACK_JOBID[$i]=$NEW_ARRAY_JOBID
        TRACK_IS_ARRAY[$i]=1
    done
fi
save_track_state() {
    {
        for i in $INDICES; do
            echo "TRACK_JOBID[$i]=${TRACK_JOBID[$i]}"
            echo "TRACK_IS_ARRAY[$i]=${TRACK_IS_ARRAY[$i]}"
        done
        echo "_any_resubmission=$_any_resubmission"
    } > "$TRACK_STATE"
}
save_track_state

while true; do
    _n_done=0
    for i in $INDICES; do
        jid=${TRACK_JOBID[$i]}
        if [ "${TRACK_IS_ARRAY[$i]}" = "1" ]; then
            query_id="${jid}_${i}"
        else
            query_id="${jid}"
        fi
        state=$(sacct -j "$query_id" --format=State%20 -X -n -P 2>/dev/null | head -1 | xargs)
        case "$state" in
            COMPLETED) _n_done=$((_n_done + 1)) ;;
            FAILED|TIMEOUT|NODE_FAIL|OUT_OF_MEMORY|CANCELLED*)
                log "task $i (job $query_id) entered terminal state '$state' -- resubmitting index $i only."
                log "  (tasks 5/7 auto-resume from models/resume_state/latest_checkpoint.pt; other tasks restart cleanly)"
                NEWJOB=$(sbatch --parsable --array=${i} "$ARRAY_SCRIPT")
                log "  resubmitted as $NEWJOB (standalone single-task job on index $i)"
                TRACK_JOBID[$i]=$NEWJOB
                TRACK_IS_ARRAY[$i]=0
                _any_resubmission=1
                save_track_state
                ;;
            *) : ;;
        esac
    done

    if [ "$_n_done" -eq 6 ]; then
        log "All 6 task indices (2-7) COMPLETED (via new array or a resubmission)."
        if [ "$_any_resubmission" -eq 1 ]; then
            log "At least one resubmission occurred -- cancelling stale-dependency collector "
            log "$NEW_COLLECT_JOBID and submitting a fresh one."
            scancel "$NEW_COLLECT_JOBID" 2>&1 || true
            FINAL_COLLECT_JOBID=$(sbatch --parsable "$COLLECT_SCRIPT")
            log "FINAL_COLLECT_JOBID=$FINAL_COLLECT_JOBID (submitted directly, all cells confirmed done)"
            NEW_COLLECT_JOBID=$FINAL_COLLECT_JOBID
            { echo "NEW_ARRAY_JOBID=$NEW_ARRAY_JOBID"; echo "NEW_COLLECT_JOBID=$NEW_COLLECT_JOBID"; } > "$STATE"
        else
            log "No resubmissions needed. Collector $NEW_COLLECT_JOBID's afterok dependency "
            log "on $NEW_ARRAY_JOBID is satisfied and it will run on its own."
        fi
        rm -f "$TRACK_STATE"
        break
    fi

    if [ "$(date +%s)" -ge "$_deadline" ]; then
        log "Phase C monitoring not finished within this invocation's time budget; self-chaining."
        NEXT=$(sbatch --parsable --dependency=afterany:${SLURM_JOB_ID} "$THIS_SCRIPT")
        log "submitted continuation: $NEXT"
        exit 0
    fi
    sleep 120
done

log "Watcher2 done. Final queue state:"
squeue -u "$USER" 2>&1
log "DONE. NEW_ARRAY_JOBID=$NEW_ARRAY_JOBID NEW_COLLECT_JOBID=$NEW_COLLECT_JOBID"
