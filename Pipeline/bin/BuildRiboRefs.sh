#!/usr/bin/env bash
# Build the Ribo-seq references ONCE, then cache. RAM-light (no STAR genome).
#   1. contam  : bowtie2 index of rRNA/tRNA/sno/sn/misc contaminants, extracted BY BIOTYPE
#                from the GENCODE transcripts fasta (self-contained), + GtRNAdb cyto tRNAs if reachable.
#   2. pc_tx   : bowtie2 index of GENCODE protein-coding transcripts (RPF alignment target).
#                Its FASTA headers carry transcript-relative CDS:start-end -> no GTF needed.
#   3. cds_annotation.tsv : tx(nover)  ensg(nover)  symbol  txlen  cds_start  cds_end  (1-based, inclusive)
# Usage: BuildRiboRefs.sh <refdir> <gencode_transcripts.fa.gz> [gencode_release]
# Env: MM (micromamba bin), ENV (env name, default ribo)
set -uo pipefail
REFDIR="$1"; TXFA="$2"; REL="${3:-46}"
MM="${MM:-$HOME/micromamba/bin/micromamba}"; ENV="${ENV:-ribo}"
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
mkdir -p "$REFDIR"; cd "$REFDIR"
run(){ "$MM" run -n "$ENV" "$@"; }

# ---------- 1. contaminant fasta (by biotype, field 8 of GENCODE header) ----------
if [ ! -s "$REFDIR/contam.fa" ]; then
  echo "[refs] extracting contaminant transcripts by biotype ..."
  zcat "$TXFA" | awk -F'|' '
    BEGIN{ split("rRNA rRNA_pseudogene Mt_rRNA Mt_tRNA snoRNA snRNA scaRNA misc_RNA vault_RNA sRNA ribozyme miRNA",a," "); for(i in a)C[a[i]]=1 }
    /^>/{ keep=(($8) in C) }
    { if(keep) print }' > "$REFDIR/contam.fa"
  # cytoplasmic tRNAs from GtRNAdb (best-effort; footprints that miss it just stay unmapped downstream)
  if curl -sfL "http://gtrnadb.ucsc.edu/genomes/eukaryota/Hsapi38/hg38-tRNAs.fa" -o "$REFDIR/hg38-tRNAs.fa"; then
    cat "$REFDIR/hg38-tRNAs.fa" >> "$REFDIR/contam.fa"; echo "[refs] added GtRNAdb cyto tRNAs"
  else echo "[refs] GtRNAdb unreachable -> proceeding with GENCODE contaminants only"; fi
  echo "[refs] contam.fa records: $(grep -c '^>' "$REFDIR/contam.fa")"
fi
if [ ! -s "$REFDIR/contam.1.bt2" ] && [ ! -s "$REFDIR/contam.1.bt2l" ]; then
  echo "[refs] bowtie2-build contam ..."; run bowtie2-build --threads 8 "$REFDIR/contam.fa" "$REFDIR/contam" > "$REFDIR/contam.build.log" 2>&1
fi

# ---------- 2. protein-coding transcriptome (RPF target, CDS in header) ----------
PCFA="$REFDIR/gencode.v${REL}.pc_transcripts.fa.gz"
if [ ! -s "$PCFA" ]; then
  echo "[refs] downloading pc_transcripts ..."
  curl -fL --retry 10 --retry-all-errors -o "$PCFA" \
    "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_${REL}/gencode.v${REL}.pc_transcripts.fa.gz"
fi
if [ ! -s "$REFDIR/pc_tx.1.bt2" ] && [ ! -s "$REFDIR/pc_tx.1.bt2l" ]; then
  echo "[refs] bowtie2-build pc_tx ..."; run bowtie2-build --threads 8 "$PCFA" "$REFDIR/pc_tx" > "$REFDIR/pc_tx.build.log" 2>&1
fi

# ---------- 3. CDS annotation table from pc_transcripts headers ----------
if [ ! -s "$REFDIR/cds_annotation.tsv" ]; then
  echo "[refs] parsing CDS annotation from headers ..."
  run python - "$PCFA" "$REFDIR/cds_annotation.tsv" <<'PY'
import sys, gzip, re
fa, out = sys.argv[1], sys.argv[2]
op = gzip.open if fa.endswith(".gz") else open
n=0
with op(fa,"rt") as fh, open(out,"w") as o:
    o.write("tx\tensg\tsymbol\ttxlen\tcds_start\tcds_end\n")
    for line in fh:
        if not line.startswith(">"): continue
        f=line[1:].strip().split("|")
        m=re.search(r"CDS:(\d+)-(\d+)", line)
        if not m: continue
        tx=f[0].split(".")[0]; ensg=f[1].split(".")[0]; sym=f[5]; txlen=f[6]
        o.write(f"{tx}\t{ensg}\t{sym}\t{txlen}\t{m.group(1)}\t{m.group(2)}\n"); n+=1
print("[refs] cds_annotation rows:", n)
PY
fi
echo "[refs] DONE. contents:"; ls -la "$REFDIR"
