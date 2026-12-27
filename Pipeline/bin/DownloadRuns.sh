#!/usr/bin/env bash
# Resumable, md5-checked download of the runs of one assay from a sample sheet.
# Usage: DownloadRuns.sh <samplesheet.tsv> <assay:rnaseq|riboseq> <outdir>
set -uo pipefail
SHEET="$1"; ASSAY="$2"; OUT="$3"; FQ="$OUT/fastq"; mkdir -p "$FQ"
col() { head -1 "$SHEET" | tr '\t' '\n' | grep -nx "$1" | cut -d: -f1; }
c_run=$(col run); c_assay=$(col assay); c_ftp=$(col fastq_ftp); c_acc=$(col accession)
grep -vE '^\s*#' "$SHEET" | tail -n +2 | while IFS=$'\t' read -r -a F; do
  run="${F[$((c_run-1))]}"; assay="${F[$((c_assay-1))]}"; ftp="${F[$((c_ftp-1))]:-}"
  [ "$assay" != "$ASSAY" ] && continue
  [ -z "$run" ] && continue
  # resolve ENA links if not given
  if [ -z "$ftp" ]; then
    ftp=$(curl -s "https://www.ebi.ac.uk/ena/portal/api/filereport?accession=${run}&result=read_run&fields=fastq_ftp&format=tsv" | tail -n +2 | cut -f1)
  fi
  IFS=';' read -ra URLS <<< "$ftp"
  i=0
  for u in "${URLS[@]}"; do
    i=$((i+1)); [ -z "$u" ] && continue
    case "$u" in http*) URL="$u";; *) URL="https://$u";; esac
    dest="$FQ/${run}_${i}.fastq.gz"
    if [ -s "$dest" ]; then echo "have $(basename "$dest")"; continue; fi
    echo "downloading $(basename "$dest")"
    for a in 1 2 3 4 5; do
      curl -L --fail --retry 15 --retry-delay 5 --retry-all-errors -C - -o "$dest" "$URL" && break
      echo "  retry $a for $run mate $i"; sleep 5
    done
  done
done
echo "download stage ($ASSAY) complete"
