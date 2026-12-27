#!/usr/bin/env bash
# Ribo-seq footprint processing -- RAM-FEASIBLE TRANSCRIPTOME ROUTE (validated on GSE141013).
# A full STAR human genome index needs ~30 GB; WSL here sees ~15 GB, so we align footprints to the
# GENCODE protein-coding TRANSCRIPTOME with bowtie2 (index ~180 MB, <2 GB RAM). The pc_transcripts
# FASTA header carries transcript-relative CDS:start-end, so P-site periodicity + CDS counts need no GTF.
#
# Per single-end riboseq run: download(md5,resumable) -> cutadapt 3' adapter -> bowtie2 rRNA/tRNA depletion
#   -> 26-34 nt size-selection -> bowtie2 vs pc_transcriptome (sense only) -> sorted+indexed BAM.
# P-site offset + 3-nt periodicity QC + CDS gene counts are done by RiboPsiteCounts.py on the BAMs.
#
# Usage: ProcessRiboSeq.sh <ribo_sample_map.tsv> <outdir>
# Env: MM (micromamba bin), ENV (default ribo), THREADS, RIBO_ADAPTER,
#      CONTAM_BT2 (bowtie2 idx base), PCTX_BT2 (bowtie2 idx base), MANIFEST (ribo_download_manifest.tsv)
set -uo pipefail
SHEET="$1"; OUT="$2"
RDIR="$OUT/ribo"; FQ="$RDIR/fastq"; LOG="$OUT/logs"; mkdir -p "$RDIR" "$FQ" "$LOG"
MM="${MM:-$HOME/micromamba/bin/micromamba}"; ENV="${ENV:-ribo}"; export MAMBA_ROOT_PREFIX="$HOME/micromamba"
THREADS="${THREADS:-24}"
ADAPTER="${RIBO_ADAPTER:-AGATCGGAAGAGCACACGTCTGAACTCCAGTCA}"   # Illumina TruSeq (confirmed: 66% of GSE141013 ribo reads)
CONTAM_BT2="${CONTAM_BT2:-$RDIR/ref/contam}"
PCTX_BT2="${PCTX_BT2:-$RDIR/ref/pc_tx}"
MANIFEST="${MANIFEST:-$OUT/results/ribo_download_manifest.tsv}"
run(){ "$MM" run -n "$ENV" "$@"; }
log(){ echo "$*" | tee -a "$OUT/pipeline.log"; }

col(){ head -1 "$SHEET" | tr '\t' '\n' | grep -nx "$1" | cut -d: -f1; }
c_run=$(col run_accession)
RUNS_FILE="${RUNS_FILE:-}"

md5of(){ md5sum "$1" | awk '{print $1}'; }

grep -vE '^\s*#' "$SHEET" | tail -n +2 | while IFS=$'\t' read -r -a F; do
  run="${F[$((c_run-1))]}"; [ -z "$run" ] && continue
  if [ -n "$RUNS_FILE" ] && [ -f "$RUNS_FILE" ]; then grep -qx "$run" "$RUNS_FILE" || continue; fi
  BAM="$RDIR/$run/Aligned.bam"
  if [ -s "$BAM" ] && [ -s "$BAM.bai" ]; then log "ribo BAM present: $run"; continue; fi
  mkdir -p "$RDIR/$run"
  log "=== [ribo] $run $(date) ==="

  # 1. download (SE) + md5
  read -r URL MD5 < <(awk -F'\t' -v r="$run" '$1==r{print $5"\t"$6}' "$MANIFEST" | head -1)
  RAW="$FQ/$run.fastq.gz"
  if [ ! -s "$RAW" ] || [ "$(md5of "$RAW")" != "$MD5" ]; then
    for a in 1 2 3 4 5; do
      curl -L --fail --retry 15 --retry-delay 5 --retry-all-errors -C - -o "$RAW" "$URL" || \
        curl -L --fail --retry 15 --retry-delay 5 --retry-all-errors -o "$RAW" "$URL" || true
      [ "$(md5of "$RAW")" == "$MD5" ] && { log "  md5 OK $run"; break; }
      log "  retry $a md5 $run (got $(md5of "$RAW") exp $MD5)"; rm -f "$RAW"; sleep 8
    done
    [ -s "$RAW" ] || { log "  FAIL download $run"; continue; }
  else log "  have $run md5 OK"; fi

  # 2. cutadapt 3' adapter, quality trim, drop <18 nt
  run cutadapt -a "$ADAPTER" -m 18 -q 10 --max-n 0.1 -j "$THREADS" \
      -o "$RDIR/$run/trim.fq.gz" "$RAW" > "$LOG/$run.cutadapt.log" 2>&1

  # 3. rRNA/tRNA/sno/sn depletion; keep unaligned
  run bowtie2 -x "$CONTAM_BT2" -U "$RDIR/$run/trim.fq.gz" --un-gz "$RDIR/$run/noncontam.fq.gz" \
      -p "$THREADS" -L 18 -N 1 --no-unal -S /dev/null 2> "$LOG/$run.contam.log"

  # 4. footprint size-selection 26-34 nt
  zcat "$RDIR/$run/noncontam.fq.gz" | awk 'NR%4==1{h=$0} NR%4==2{s=$0;l=length(s)} NR%4==3{p=$0} NR%4==0{if(l>=26&&l<=34)print h"\n"s"\n"p"\n"$0}' \
      | gzip > "$RDIR/$run/sized.fq.gz"

  # 5. align footprints to protein-coding transcriptome, sense strand only
  run bash -c "bowtie2 -x '$PCTX_BT2' -U '$RDIR/$run/sized.fq.gz' -p $THREADS -L 18 -N 1 --norc --no-unal 2> '$LOG/$run.align.log' | samtools sort -@ 4 -o '$BAM' - && samtools index '$BAM'"

  # stats
  al=$(grep 'overall alignment rate' "$LOG/$run.align.log" | tail -1)
  rr=$(grep 'overall alignment rate' "$LOG/$run.contam.log" | tail -1)
  log "  $run  rRNA/contam_aln=${rr}  transcriptome_aln=${al}"

  # 6. cleanup intermediates (keep BAM + raw fastq for resume)
  rm -f "$RDIR/$run/trim.fq.gz" "$RDIR/$run/noncontam.fq.gz" "$RDIR/$run/sized.fq.gz"
  log "=== [ribo] $run DONE $(date) ==="
done
log "Ribo-seq alignment stage complete"
