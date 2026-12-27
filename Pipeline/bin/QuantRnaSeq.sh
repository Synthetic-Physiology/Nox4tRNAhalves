#!/usr/bin/env bash
# RNA-seq quantification: fastp -> salmon, per rnaseq run. Skips runs already quantified.
# Usage: QuantRnaSeq.sh <samplesheet.tsv> <outdir>
# Env overrides: SALMON_INDEX (default = the KS2059 GENCODE v46 index), THREADS, SALMON_BIN
set -uo pipefail
SHEET="$1"; OUT="$2"; FQ="$OUT/fastq"; QDIR="$OUT/quant"; mkdir -p "$QDIR" "$OUT/logs"
THREADS="${THREADS:-24}"
SALMON_INDEX="${SALMON_INDEX:-RiboSeq/KS2059RNASeq/index/gencode_v46_salmon}"
SALMON="${SALMON_BIN:-salmon}"; FASTP="${FASTP_BIN:-fastp}"
command -v "$SALMON" >/dev/null 2>&1 || { echo "salmon not on PATH; activate the env (e.g. micromamba run -n ks2059)"; exit 3; }
col() { head -1 "$SHEET" | tr '\t' '\n' | grep -nx "$1" | cut -d: -f1; }
c_run=$(col run); c_assay=$(col assay)
grep -vE '^\s*#' "$SHEET" | tail -n +2 | while IFS=$'\t' read -r -a F; do
  run="${F[$((c_run-1))]}"; assay="${F[$((c_assay-1))]}"
  [ "$assay" != "rnaseq" ] && continue
  [ -s "$QDIR/$run/quant.sf" ] && { echo "quant done: $run"; continue; }
  r1="$FQ/${run}_1.fastq.gz"; r2="$FQ/${run}_2.fastq.gz"
  [ -s "$r1" ] || { echo "MISSING fastq for $run -> skip"; continue; }
  t1="$FQ/${run}_1.trim.fq.gz"; t2="$FQ/${run}_2.trim.fq.gz"
  if [ -s "$r2" ]; then
    "$FASTP" -i "$r1" -I "$r2" -o "$t1" -O "$t2" --thread 12 \
      --json "$OUT/logs/$run.fastp.json" --html "$OUT/logs/$run.fastp.html" 2>"$OUT/logs/$run.fastp.err" || true
    "$SALMON" quant -i "$SALMON_INDEX" -l A -1 "$t1" -2 "$t2" \
      --gcBias --seqBias -p "$THREADS" -o "$QDIR/$run" 2>"$OUT/logs/$run.salmon.err"
  else
    "$FASTP" -i "$r1" -o "$t1" --thread 12 --json "$OUT/logs/$run.fastp.json" --html "$OUT/logs/$run.fastp.html" 2>"$OUT/logs/$run.fastp.err" || true
    "$SALMON" quant -i "$SALMON_INDEX" -l A -r "$t1" --gcBias -p "$THREADS" -o "$QDIR/$run" 2>"$OUT/logs/$run.salmon.err"
  fi
  rm -f "$t1" "$t2"
  mr=$(grep -o 'mapping rate = [0-9.]*' "$QDIR/$run/logs/salmon_quant.log" 2>/dev/null | tail -1)
  echo "quant $run  $mr"
done
echo "RNA quant stage complete"
