#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=std_watcher
#SBATCH --output=/path/to/repo/0508/_shared_split_src/watcher_logs/watcher_%j.out
#SBATCH --error=/path/to/repo/0508/_shared_split_src/watcher_logs/watcher_%j.err
#SBATCH --time=71:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
# No --gres=gpu -- CPU-only, on the the CPU partition (confirmed
# usable: this partition requires no GPU TRES). SLURM client tools
# (squeue/sbatch/sacct) confirmed callable from within a compute job on
# this cluster (tested this session, job 17478803).
#
# Persistence: this IS the persistence mechanism -- a genuine SLURM job,
# scheduled and run by the cluster itself, independent of any interactive
# shell, or SSH connection. It survives all three by
# construction. Self-chains (resubmits itself with --dependency=afterany
# on its own job ID) if it runs out of its 71h budget before its work is
# done, so total watch duration is not capped at 71h.

set -uo pipefail
BASE=/path/to/repo/0508
SSRC=$BASE/_shared_split_src
STATE=$SSRC/watcher_logs/state.env
ARRAY_SCRIPT=$SSRC/run_distilbert_plain_and_tinyseed_array.sbatch
COLLECT_SCRIPT=$SSRC/run_collect_final_25cell.sbatch
THIS_SCRIPT=$SSRC/watcher_submit_and_monitor.sbatch
mkdir -p "$SSRC/watcher_logs"

log() { echo "[$(date -Is)] $*"; }

# ---- Phase 0: load any state from a previous (self-chained) invocation ----
ARRAY_JOBID=""
COLLECT_JOBID=""
if [ -f "$STATE" ]; then
    source "$STATE"
    log "loaded prior state: ARRAY_JOBID=${ARRAY_JOBID:-<unset>} COLLECT_JOBID=${COLLECT_JOBID:-<unset>}"
fi

# ---- Phase 1: wait for the ENTIRE queue (any job name) to drain, unless
#      we already submitted the array in a prior invocation ----
# Returns (via stdout) every queued/running row for this user EXCEPT this
# watcher invocation itself -- excluded both by exact job ID
# ($SLURM_JOB_ID, which SLURM sets for every invocation, including
# self-chained continuations, so this is correct on every re-run) AND
# defensively by job name (std_watcher), in case a future edit ever
# submits the watcher without going through $SLURM_JOB_ID cleanly. This
# is the ONLY function Phase 1's wait condition is allowed to use --
# never a bare `squeue -u $USER`, which would always see this job's own
# row and deadlock forever (caught in review before submission: watcher
# job 17478812 ran for >2h making zero progress for exactly this reason;
# cancelled, never got past Phase 1, no array/collector were submitted).
other_user_jobs() {
    squeue -u "$USER" -h -o "%i %j" 2>/dev/null \
        | awk -v self="$SLURM_JOB_ID" '$1 != self && $2 != "std_watcher" && $1 !~ ("^" self "_")'
}

# ---- DependencyNeverSatisfied / InvalidDependency safeguard (alert-only).
# Detects a blocking job whose dependency can never resolve (e.g. an
# ablation task FAILED/TIMEOUT'd, leaving a downstream job permanently
# PENDING). This does NOT cancel anything, does NOT submit the array, and
# does NOT attempt recovery -- it only makes the condition visible in the
# log instead of the watcher waiting silently forever (Phase 1's plain
# non-emptiness check on other_user_jobs() cannot tell "still progressing"
# apart from "permanently stuck": a DependencyNeverSatisfied job stays PD
# in the queue indefinitely and keeps other_user_jobs() non-empty
# forever). Logs each affected job ID once per script invocation (not
# every 30s poll) via the ALERTED_STUCK_DEPS associative array.
declare -A ALERTED_STUCK_DEPS
check_stuck_dependencies() {
    local rows
    rows=$(squeue -u "$USER" -h -o "%i|%j|%T|%r" 2>/dev/null \
        | awk -F'|' -v self="$SLURM_JOB_ID" '$1 != self && $2 != "std_watcher" && $1 !~ ("^" self "_")')
    [ -z "$rows" ] && return 0
    while IFS='|' read -r jid jname jstate jreason; do
        [ -z "$jid" ] && continue
        case "$jreason" in
            *DependencyNeverSatisfied*|*InvalidDependency*)
                if [ -z "${ALERTED_STUCK_DEPS[$jid]:-}" ]; then
                    log "[ALERT] job $jid ($jname) state=$jstate reason=$jreason"
                    log "[ALERT]   this dependency can never resolve on its own -- an upstream"
                    log "[ALERT]   job likely ended FAILED/TIMEOUT. Watcher will KEEP WAITING"
                    log "[ALERT]   (alert-only: no cancellation, no auto-recovery, array/collector"
                    log "[ALERT]   NOT submitted). Human review needed to unblock this."
                    ALERTED_STUCK_DEPS[$jid]=1
                fi
                ;;
        esac
    done <<< "$rows"
}

if [ -z "$ARRAY_JOBID" ]; then
    log "Phase 1: waiting for every OTHER queued/running job of ours to leave "
    log "the queue (this watcher's own row, job $SLURM_JOB_ID, is explicitly "
    log "excluded from the check -- see other_user_jobs() above). Broadened "
    log "per instruction: not just abl_d2f_* -- ANY other job of ours, "
    log "including dependency-pending jobs with other names, since nothing "
    log "besides D2Former-ablation work (and this watcher) should be queued "
    log "right now."
    log "Sanity check right now -- other_user_jobs() currently returns:"
    other_user_jobs | tee -a /dev/stderr
    _deadline=$(( $(date +%s) + 70*3600 ))  # leave 1h margin inside the 71h budget
    while [ -n "$(other_user_jobs)" ]; do
        check_stuck_dependencies
        if [ "$(date +%s)" -ge "$_deadline" ]; then
            log "Phase 1 not done within this invocation's time budget; self-chaining."
            NEXT=$(sbatch --parsable --dependency=afterany:${SLURM_JOB_ID} "$THIS_SCRIPT")
            log "submitted continuation: $NEXT"
            exit 0
        fi
        sleep 30
    done
    log "Phase 1 complete: no other jobs of ours remain queued."
    squeue -u "$USER" 2>&1 | tee -a /dev/stderr

    log "Phase 2: submitting the 8-task array."
    ARRAY_JOBID=$(sbatch --parsable "$ARRAY_SCRIPT")
    log "ARRAY_JOBID=$ARRAY_JOBID  (command: sbatch $ARRAY_SCRIPT)"

    COLLECT_JOBID=$(sbatch --parsable --dependency=afterok:${ARRAY_JOBID} "$COLLECT_SCRIPT")
    log "COLLECT_JOBID=$COLLECT_JOBID  (command: sbatch --dependency=afterok:${ARRAY_JOBID} $COLLECT_SCRIPT)"

    {
        echo "ARRAY_JOBID=$ARRAY_JOBID"
        echo "COLLECT_JOBID=$COLLECT_JOBID"
    } > "$STATE"

    log "post-submission queue state:"
    squeue -u "$USER" 2>&1 | tee -a /dev/stderr
fi

# ---- Phase 3: monitor each task index's LATEST attempt (the original
#      array task, or a resubmitted single-task job if it failed once
#      already) and resubmit only failed/timed-out indices (reusing their
#      existing resume state where the task supports it -- tasks 5 and
#      7). IMPORTANT: SLURM's afterok dependency on the collector is
#      pinned to the ORIGINAL array job's own recorded exit codes -- if a
#      task fails and is resubmitted as a SEPARATE job, the original
#      array's record for that index stays FAILED forever, so that
#      dependency can never be satisfied even after the resubmission
#      succeeds. If any resubmission happens, this phase cancels the
#      stale-dependency collector and submits a fresh one once every
#      index's LATEST attempt has COMPLETED. ----
log "Phase 3: monitoring array $ARRAY_JOBID for per-task failures."
TRACK_STATE=$SSRC/watcher_logs/track_state.env
declare -A TRACK_JOBID    # task_index -> job id whose state we currently trust (array or a resubmission)
declare -A TRACK_IS_ARRAY # task_index -> 1 if TRACK_JOBID is the original array (so we query it as ${id}_${idx}), else standalone
_any_resubmission=0
if [ -f "$TRACK_STATE" ]; then
    log "loading persisted per-task tracking state from a prior (self-chained) invocation"
    source "$TRACK_STATE"
else
    for i in 0 1 2 3 4 5 6 7; do
        TRACK_JOBID[$i]=$ARRAY_JOBID
        TRACK_IS_ARRAY[$i]=1
    done
fi
save_track_state() {
    {
        for i in 0 1 2 3 4 5 6 7; do
            echo "TRACK_JOBID[$i]=${TRACK_JOBID[$i]}"
            echo "TRACK_IS_ARRAY[$i]=${TRACK_IS_ARRAY[$i]}"
        done
        echo "_any_resubmission=$_any_resubmission"
    } > "$TRACK_STATE"
}
save_track_state
_deadline=$(( $(date +%s) + 70*3600 ))

while true; do
    _n_done=0
    for i in 0 1 2 3 4 5 6 7; do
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
            *) : ;;  # still pending/running -- not done, not failed
        esac
    done

    if [ "$_n_done" -eq 8 ]; then
        log "All 8 task indices COMPLETED (via original array or a resubmission)."
        if [ "$_any_resubmission" -eq 1 ]; then
            log "At least one resubmission occurred -- the original afterok:${ARRAY_JOBID} "
            log "dependency on collector job $COLLECT_JOBID can never be satisfied. Cancelling "
            log "it and submitting a fresh collector now that every index is verified done."
            scancel "$COLLECT_JOBID" 2>&1 || true
            NEW_COLLECT_JOBID=$(sbatch --parsable "$COLLECT_SCRIPT")
            log "NEW COLLECT_JOBID=$NEW_COLLECT_JOBID (submitted directly, all 8 cells confirmed done)"
            COLLECT_JOBID=$NEW_COLLECT_JOBID
            { echo "ARRAY_JOBID=$ARRAY_JOBID"; echo "COLLECT_JOBID=$COLLECT_JOBID"; } > "$STATE"
        else
            log "No resubmissions were needed. Collector $COLLECT_JOBID's original "
            log "afterok:${ARRAY_JOBID} dependency is satisfied and it will run on its own."
        fi
        rm -f "$TRACK_STATE"
        break
    fi

    if [ "$(date +%s)" -ge "$_deadline" ]; then
        log "Phase 3 monitoring not finished within this invocation's time budget; self-chaining."
        NEXT=$(sbatch --parsable --dependency=afterany:${SLURM_JOB_ID} "$THIS_SCRIPT")
        log "submitted continuation: $NEXT"
        exit 0
    fi
    sleep 120
done

log "Watcher done. Final queue state:"
squeue -u "$USER" 2>&1
log "DONE. ARRAY_JOBID=$ARRAY_JOBID COLLECT_JOBID=$COLLECT_JOBID"
