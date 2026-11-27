#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=std_watch57
#SBATCH --output=/path/to/repo/0508/_shared_split_src/watcher_logs/watch57_%j.out
#SBATCH --error=/path/to/repo/0508/_shared_split_src/watcher_logs/watch57_%j.err
#SBATCH --time=71:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G

# -------------------------------------------------------------------------
# MINIMAL RESUME-ONLY WATCHER for standardized array indices 5 and 7 ONLY.
#
#   index 5 = CICDDoS2019 TinySEED   (currently array element 17497906_5)
#   index 7 = BCCC TinySEED          (currently array element 17497913_7)
#
# These are the two TinySEED tasks that persist a job-ID-independent
# per-epoch checkpoint to models/resume_state/latest_checkpoint.pt and
# auto-resume from it (see run_distilbert_plain_and_tinyseed_array.sbatch
# lines 53-60). This watcher exists so that a wall-clock TIMEOUT (or a
# node/infra failure) on either one is recovered automatically instead of
# permanently dooming the final collector.
#
# SCOPE -- deliberately narrow:
#   * Watches ONLY indices 5 and 7. It does not touch indices 2,3,4,6,
#     does not submit any plain-DistilBERT task, does not run the
#     collector, does not alter the backbone guard or any manuscript file.
#   * Resubmits ONLY on TIMEOUT / NODE_FAIL / PREEMPTED -- states where
#     re-running the SAME index cleanly continues from the last saved
#     epoch. On a plain FAILED / OUT_OF_MEMORY / CANCELLED it ALERTS in
#     the log and stops touching that index (a code/data problem is not
#     something a blind resubmit should paper over).
#   * Hard cap of MAX_RESUB=4 resubmissions per index.
#
# COLLECTOR DEPENDENCY:
#   The live collector is 17497930 (the originally-referenced 17497912 was
#   auto-cancelled by SLURM on 2026-09-10 when 17497906_3 FAILED, and was
#   replaced). Its afterok dependency currently names the six array
#   elements 2,3,4,5,6,7. When this watcher resubmits index 5 or 7 the old
#   element id becomes unsatisfiable, so SLURM auto-cancels the collector;
#   this watcher then rebuilds the full 6-element dependency with the new
#   element id substituted in and submits a fresh collector (or, if the
#   collector is somehow still PENDING, updates it in place via scontrol).
#   The four non-watched elements are pinned to their current ids -- if
#   they have already COMPLETED by then, naming them in afterok is
#   harmless (SLURM treats an afterok on a completed job as satisfied).
# -------------------------------------------------------------------------

set -uo pipefail

SSRC=/path/to/repo/0508/_shared_split_src
ARRAY_SCRIPT=$SSRC/run_distilbert_plain_and_tinyseed_array.sbatch
COLLECT_SCRIPT=$SSRC/run_collect_final_25cell.sbatch
THIS_SCRIPT=$SSRC/watcher_resume_5_7.sbatch
STATE=$SSRC/watcher_logs/state_resume57.env
mkdir -p "$SSRC/watcher_logs"

log() { echo "[$(date -Is)] $*"; }

# Single deadline for this whole invocation (70h of the 71h SBATCH
# budget), shared across the loop so a self-chained continuation starts a
# fresh clock rather than inheriting a spent one.
_deadline=$(( $(date +%s) + 70*3600 ))

# --- fixed (non-watched) array elements feeding the collector dependency
DEP_2=17497906_2
DEP_3=17497954_3
DEP_4=17497928_4
DEP_6=17497906_6
MAX_RESUB=4

# --- mutable state (persisted so a self-chained continuation resumes it)
JOB5=17497906_5
JOB7=17497913_7
COLLECTOR=17497955
N_RESUB_5=0
N_RESUB_7=0
DONE_5=0
DONE_7=0
declare -A ALERTED

if [ -f "$STATE" ]; then
    # shellcheck disable=SC1090
    source "$STATE"
    log "loaded prior state: JOB5=$JOB5 JOB7=$JOB7 COLLECTOR=$COLLECTOR N_RESUB_5=$N_RESUB_5 N_RESUB_7=$N_RESUB_7 DONE_5=$DONE_5 DONE_7=$DONE_7"
fi

save_state() {
    {
        echo "JOB5=$JOB5"
        echo "JOB7=$JOB7"
        echo "COLLECTOR=$COLLECTOR"
        echo "N_RESUB_5=$N_RESUB_5"
        echo "N_RESUB_7=$N_RESUB_7"
        echo "DONE_5=$DONE_5"
        echo "DONE_7=$DONE_7"
    } > "$STATE"
}
save_state

# element state via sacct, taking the first (parent) row, trimmed
task_state() {
    sacct -j "$1" --format=State%20 -X -n -P 2>/dev/null | head -1 | xargs
}

# full 6-element afterok dependency string with current mutable ids
build_dep() {
    echo "afterok:${DEP_2}:${DEP_3}:${DEP_4}:${JOB5}:${DEP_6}:${JOB7}"
}

# collector is PENDING in the queue?
collector_pending() {
    squeue -j "$COLLECTOR" -h -o "%T" 2>/dev/null | grep -q "PENDING"
}

# After a resubmission, make sure a collector with the corrected
# dependency exists.
refresh_collector() {
    local dep
    dep=$(build_dep)
    if collector_pending; then
        if scontrol update JobId="$COLLECTOR" Dependency="$dep" 2>>"$SSRC/watcher_logs/watch57_scontrol.log"; then
            log "updated collector $COLLECTOR dependency in place -> $dep"
            return
        fi
        log "[WARN] scontrol update of collector $COLLECTOR failed; will submit a fresh one"
    else
        log "collector $COLLECTOR is not PENDING (likely auto-cancelled by the unsatisfiable old element); submitting a fresh collector"
    fi
    local newc
    newc=$(sbatch --parsable --dependency="$dep" "$COLLECT_SCRIPT" 2>>"$SSRC/watcher_logs/watch57_scontrol.log")
    if [ -n "${newc:-}" ]; then
        COLLECTOR=$newc
        save_state
        log "submitted fresh collector $COLLECTOR with dependency $dep"
    else
        log "[ALERT] failed to submit a fresh collector; manual attention needed. Intended dependency: $dep"
    fi
}

handle_index() {
    local idx=$1 jobvar=$2 nvar=$3 donevar=$4
    local jid=${!jobvar} n=${!nvar} done=${!donevar}
    [ "$done" = "1" ] && return
    local st
    st=$(task_state "$jid")
    case "$st" in
        COMPLETED)
            log "index $idx ($jid) COMPLETED."
            printf -v "$donevar" '%s' 1
            save_state
            ;;
        TIMEOUT|NODE_FAIL|PREEMPTED|BOOT_FAIL)
            if [ "$n" -ge "$MAX_RESUB" ]; then
                if [ -z "${ALERTED[$idx]:-}" ]; then
                    log "[ALERT] index $idx ($jid) ended '$st' but hit MAX_RESUB=$MAX_RESUB; NOT resubmitting again. Manual attention needed."
                    ALERTED[$idx]=1
                fi
                return
            fi
            log "index $idx ($jid) ended '$st' -- resubmitting index $idx (auto-resumes from models/resume_state/latest_checkpoint.pt)."
            local newj
            newj=$(sbatch --parsable --array="${idx}" "$ARRAY_SCRIPT")
            if [ -z "${newj:-}" ]; then
                log "[ALERT] resubmit of index $idx failed (empty job id from sbatch). Manual attention needed."
                return
            fi
            printf -v "$jobvar" '%s' "${newj}_${idx}"
            printf -v "$nvar" '%s' "$(( n + 1 ))"
            save_state
            log "index $idx resubmitted as ${newj}_${idx} (resubmission #$(( n + 1 )))"
            refresh_collector
            ;;
        FAILED|OUT_OF_MEMORY|CANCELLED|CANCELLED*|DEADLINE|REVOKED)
            if [ -z "${ALERTED[$idx]:-}" ]; then
                log "[ALERT] index $idx ($jid) ended '$st' -- this is NOT a timeout/infra failure."
                log "[ALERT] Resume-only watcher will NOT auto-resubmit it. Investigate the task log, fix, and resubmit manually."
                ALERTED[$idx]=1
            fi
            ;;
        ""|PENDING|RUNNING|REQUEUED|RESIZING|SUSPENDED|COMPLETING)
            : # still in flight -- keep waiting
            ;;
        *)
            log "index $idx ($jid) in unrecognised state '$st' -- treating as in-flight, continuing to watch."
            ;;
    esac
}

log "watcher_resume_5_7 started. Watching index 5 ($JOB5) and index 7 ($JOB7). Collector = $COLLECTOR."
log "initial dependency string would be: $(build_dep)"

while true; do
    handle_index 5 JOB5 N_RESUB_5 DONE_5
    handle_index 7 JOB7 N_RESUB_7 DONE_7

    if [ "$DONE_5" = "1" ] && [ "$DONE_7" = "1" ]; then
        log "both index 5 and index 7 COMPLETED. Nothing left to watch."
        log "final state: JOB5=$JOB5 JOB7=$JOB7 COLLECTOR=$COLLECTOR"
        log "final queue:"; squeue -u "$USER" 2>&1
        exit 0
    fi

    if [ "$(date +%s)" -ge "$_deadline" ]; then
        log "invocation time budget reached; self-chaining a continuation."
        NEXT=$(sbatch --parsable --dependency=afterany:"${SLURM_JOB_ID}" "$THIS_SCRIPT")
        log "submitted continuation: ${NEXT:-<failed>}"
        exit 0
    fi

    sleep 120
done
