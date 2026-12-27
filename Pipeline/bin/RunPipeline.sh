#!/usr/bin/env bash
# RiboRnaPipeline entrypoint. Detects PC (WSL) vs HPC (SLURM), runs the RNA and/or
# Ribo arm robustly (survives session close), and prints the monitoring cheat-sheet.
# Usage:
#   bash bin/RunPipeline.sh --samplesheet config/GSE141013.tsv --outdir runs/GSE141013 [--rna] [--ribo] [--now]
set -uo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
SHEET=""; OUT=""; DO_RNA=0; DO_RIBO=0; LAUNCH_NOW=0
while [ $# -gt 0 ]; do case "$1" in
  --samplesheet) SHEET="$2"; shift 2;;
  --outdir) OUT="$2"; shift 2;;
  --rna) DO_RNA=1; shift;;
  --ribo) DO_RIBO=1; shift;;
  --now) LAUNCH_NOW=1; shift;;           # run inline instead of registering a detached job
  *) echo "unknown arg $1"; exit 2;;
esac; done
[ -z "$SHEET" ] && { echo "need --samplesheet"; exit 2; }
[ -z "$OUT" ] && OUT="runs/$(basename "${SHEET%.tsv}")"
[ $DO_RNA -eq 0 ] && [ $DO_RIBO -eq 0 ] && { DO_RNA=1; DO_RIBO=1; }   # default: both
mkdir -p "$OUT"/{fastq,quant,results,logs}
LOG="$OUT/pipeline.log"

detect_env() {
  if command -v sbatch >/dev/null 2>&1 && command -v sinfo >/dev/null 2>&1; then echo HPC
  elif grep -qi microsoft /proc/version 2>/dev/null || [ -n "${WSL_DISTRO_NAME:-}" ]; then echo PC
  elif uname -s | grep -qiE 'linux'; then echo LINUX
  else echo UNKNOWN; fi
}
ENVKIND="$(detect_env)"
echo "Detected environment: $ENVKIND"

cheatsheet_hpc() {
  cat <<'EOF'
--- HPC monitoring cheat-sheet ---
  squeue -u $USER                                  # your queued/running jobs
  sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS,NodeList
  tail -f <outdir>/pipeline.log                    # live progress
  scancel <jobid>                                  # stop a job
--- if you run interactively in tmux (so it survives logoff) ---
  tmux new -s ribo        # start ;   Ctrl-b then d = DETACH ;   tmux attach -t ribo = REATTACH
  (screen: screen -S ribo ; Ctrl-a d ; screen -r ribo)
Prefer sbatch for long jobs — then you don't need tmux at all.
EOF
}
cheatsheet_pc() {
  cat <<EOF
--- PC monitoring ---
  schtasks /query /tn RiboRnaPipeline_$(basename "$OUT") /v /fo LIST
  tail -f "$LOG"
Keep the PC on and logged in while it runs (monitor sleep is fine; logging off is not).
EOF
}

# The actual work, as one function so it can be run inline or by a Scheduled Task / sbatch.
run_workflow() {
  echo "### RUN $(date) env=$ENVKIND rna=$DO_RNA ribo=$DO_RIBO" | tee -a "$LOG"
  [ $DO_RNA -eq 1 ]  && bash "$HERE/bin/DownloadRuns.sh" "$SHEET" rnaseq  "$OUT" 2>&1 | tee -a "$LOG"
  [ $DO_RIBO -eq 1 ] && bash "$HERE/bin/DownloadRuns.sh" "$SHEET" riboseq "$OUT" 2>&1 | tee -a "$LOG"
  [ $DO_RNA -eq 1 ]  && bash "$HERE/bin/QuantRnaSeq.sh"   "$SHEET" "$OUT" 2>&1 | tee -a "$LOG"
  [ $DO_RIBO -eq 1 ] && bash "$HERE/bin/ProcessRiboSeq.sh" "$SHEET" "$OUT" 2>&1 | tee -a "$LOG"
  python "$HERE/bin/DiffExpr.py" --samplesheet "$SHEET" --outdir "$OUT" 2>&1 | tee -a "$LOG"
  echo "### PIPELINE_DONE $(date)" | tee -a "$LOG"
}

if [ $LAUNCH_NOW -eq 1 ]; then
  run_workflow; exit $?
fi

case "$ENVKIND" in
  HPC)
    JOB="$OUT/slurm_run.sbatch"
    cat > "$JOB" <<EOF
#!/usr/bin/env bash
#SBATCH --job-name=riborna_$(basename "$OUT")
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=$OUT/slurm-%j.out
bash "$HERE/bin/RunPipeline.sh" --samplesheet "$SHEET" --outdir "$OUT" $([ $DO_RNA -eq 1 ] && echo --rna) $([ $DO_RIBO -eq 1 ] && echo --ribo) --now
EOF
    echo "Submitting SLURM batch job (survives logoff):"
    echo "  sbatch $JOB"
    sbatch "$JOB" || echo "(edit partition/account in $JOB if sbatch rejects it, then resubmit)"
    cheatsheet_hpc ;;
  PC)
    # Register a Windows Scheduled Task so the run is independent of this terminal / Claude session.
    WINOUT="$(echo "$OUT" | sed 's#^/mnt/\(.\)#\U\1:#')"   # /mnt/c/... -> C:/...
    TN="RiboRnaPipeline_$(basename "$OUT")"
    BAT="$OUT/run_task.cmd"
    printf 'wsl -d Ubuntu-22.04 -e bash -lc "cd %s && bash bin/RunPipeline.sh --samplesheet %s --outdir %s %s %s --now"\r\n' \
      "$(echo "$HERE"|sed 's#^/mnt/\(.\)#\U\1:#')" "$SHEET" "$OUT" \
      "$([ $DO_RNA -eq 1 ] && echo --rna)" "$([ $DO_RIBO -eq 1 ] && echo --ribo)" > "$BAT"
    echo "Registering Windows Scheduled Task '$TN' (runs independently of this session):"
    echo "  schtasks /create /tn \"$TN\" /tr \"${WINOUT}/run_task.cmd\" /sc ONCE /st 00:00 /f"
    echo "  schtasks /run /tn \"$TN\""
    echo "(run these two commands from a normal Windows shell to launch unattended; or re-run with --now to run inline here.)"
    cheatsheet_pc ;;
  *)
    echo "Unknown/plain-Linux environment — running inline."; run_workflow ;;
esac
