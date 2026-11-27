#!/bin/bash
# Gate + submit the index-10 recovery. Submits ONLY when it is provably impossible
# for the recovery to add concurrent GPU usage:
#   * ablation arrays 17450554 and 17450555 have fully left the queue, AND
#   * no other job of this user (i.e. any BERT training/eval job) is running or pending.
# The submitted job additionally carries --dependency=afterany:17450554:17450555
# as a belt-and-braces guard. Run this from extended/ablation/.
set -euo pipefail

ARR="17450554 17450555"
ARR_IN_Q=$(squeue -h -u "$USER" -o "%i" -j ${ARR// /,} 2>/dev/null | wc -l)
OTHER=$(squeue -h -u "$USER" -o "%i %j %T" | grep -viE 'abl_d2f' || true)

echo "ablation-array tasks still in queue : $ARR_IN_Q"
echo "other (BERT etc.) jobs in queue    :"
echo "${OTHER:-  (none)}"

if [ "$ARR_IN_Q" -ne 0 ]; then
  echo "REFUSING: ablation arrays not finished."; exit 1
fi
if [ -n "$OTHER" ]; then
  echo "REFUSING: a non-ablation (BERT) job is still running/queued."; exit 1
fi

JID=$(sbatch --parsable --dependency=afterany:17450554:17450555 run_recovery_idx10.sbatch)
echo "submitted recovery job: $JID"
echo "RECOVERY_JOBID=$JID" >> .submitted_stage2_jobids.txt
