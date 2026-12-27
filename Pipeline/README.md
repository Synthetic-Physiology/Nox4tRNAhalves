# RiboRnaPipeline

A reusable, portable pipeline for downloading and analysing **Ribo-seq and RNA-seq together** — because ribosome-protected-fragment (RPF) profiles depend on mRNA level, so the RNA arm is the denominator for translation efficiency (TE = RPF / RNA), not a side quest.

It runs the same way on a **Windows PC** (via WSL) or on an **HPC** (SLURM). It is run by hand with the scripts here.

## What it does
Given an accession (GEO/SRA) or a folder of FASTQ, plus a sample sheet, it runs:
1. **Download** — resumable, md5-checked (ENA `fastq_ftp`; falls back to SRA).
2. **QC** — fastp (+ optional FastQC/MultiQC).
3. **Quantify**
   - RNA-seq: salmon against a GENCODE transcriptome index → gene counts.
   - Ribo-seq: adapter trim → rRNA/tRNA depletion → footprint size-selection (~26–34 nt) → alignment → P-site offset + 3-nt periodicity QC → CDS counts.
4. **Differential expression** — pydeseq2 / DESeq2 per contrast; paired/blocked design when replicates are matched (e.g. by collection date).
5. **Translation efficiency** — RPF vs RNA (deltaTE / anota2seq / Xtail) when both assays are present.
6. **Report** — `counts_<group>.tsv`, `DE_<contrast>.csv`, `TE_<contrast>.csv`, QC plots, and `FINDINGS.md`.

Never drop conditions/timepoints to save a download — take the full design; solve the ops separately.

## Layout
```
RiboRnaPipeline/
├── README.md
├── environment.yml              # conda/micromamba tools (salmon, fastp, star, sra-tools, snakemake, pydeseq2 …)
├── config/
│   └── SampleSheet.template.tsv # one row per run: run, accession, assay, condition, timepoint, replicate, batch
├── bin/
│   ├── RunPipeline.sh           # entrypoint: detects PC vs HPC, launches robustly, prints the cheat-sheet
│   ├── DownloadRuns.sh          # resumable, md5-checked ENA/SRA download from a sample sheet
│   ├── QuantRnaSeq.sh           # fastp + salmon per sample
│   ├── ProcessRiboSeq.sh        # Ribo-seq footprint pipeline (validated on GSE141013)
│   └── DiffExpr.py              # aggregate → pydeseq2 DE (+ paired design) → TE hook   (RNA arm validated)
└── runs/                        # per-dataset outputs (created at run time)
```

## Prerequisites
- A conda/mamba env from `environment.yml` (the PC copy reuses the existing `ks2059` micromamba env under WSL; the HPC copy builds its own).
- A GENCODE transcriptome index for salmon (RNA) and a genome + annotation for Ribo-seq.

## Running

### On the PC (Windows + WSL)
```
bash bin/RunPipeline.sh --dataset GSE141013 --outdir runs/GSE141013 --samplesheet config/GSE141013.tsv
```
Long jobs must survive you logging off / closing the terminal, and WSL background jobs do NOT survive the launching `wsl.exe` closing. So `RunPipeline.sh` on the PC registers a **Windows Scheduled Task** that runs the workflow independently of any terminal or Claude session. Check/monitor:
```
schtasks /query /tn RiboRnaPipeline_<dataset> /v /fo LIST
tail -f runs/<dataset>/pipeline.log            # from Git Bash / WSL
```
Keep the PC on and logged in; sleep of the *monitor* is fine, logging *off* the Windows user is not.

### On the HPC (SLURM)
`RunPipeline.sh` detects SLURM and submits the workflow as a **batch job** (`sbatch`) — batch jobs survive you logging off, no tmux needed. It prints:
```
# submit
sbatch bin/slurm_run.sbatch          # (generated per dataset)
# monitor
squeue -u $USER
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS
tail -f runs/<dataset>/pipeline.log
```

### tmux / screen cheat-sheet (for interactive HPC work you *don't* want to lose)
```
tmux new -s ribo         # start a named session
#   … run things …
Ctrl-b  then  d          # DETACH (leave it running, safe to log off)
tmux ls                  # list sessions
tmux attach -t ribo      # REATTACH later
#   screen equivalents: screen -S ribo ; Ctrl-a d ; screen -ls ; screen -r ribo
```
Prefer `sbatch` for anything long — then you don't need to remember any of this.

## Sample sheet
Tab-separated, one row per sequencing run (see `config/SampleSheet.template.tsv`):
```
run           accession   assay     condition    timepoint  replicate  batch   fastq_ftp
SRR10533435   GSE141013   rnaseq    control      T0         1          d1      ftp.sra.ebi.ac.uk/...
SRRxxxxxxxx   GSE141013   riboseq   irradiated   T24        3          d3      ftp.sra.ebi.ac.uk/...
```
- `assay` = `rnaseq` or `riboseq`. `condition` is the biology; `timepoint`/`replicate`/`batch` support timecourses and paired designs. Assign condition from a positive control (e.g. the induced/overexpressed gene) when the run→sample map is missing.

## Ribo-seq arm — the RAM-feasible transcriptome route (validated on GSE141013)

A full STAR **genome** index for GRCh38 needs ~30 GB RAM to build and load. On this PC, WSL2 sees only **~15 GB** (default = 50% of the 31.8 GB host; raise it in `%UserProfile%\.wslconfig` if you must). So we do **not** build a STAR genome. Instead footprints are aligned to the GENCODE **protein-coding transcriptome** with bowtie2 (index ~180 MB, <2 GB RAM). The `pc_transcripts` FASTA header carries transcript-relative `CDS:start-end`, so P-site periodicity and CDS counts need **no GTF**.

Pipeline (`bin/ProcessRiboSeq.sh`, single-end): `cutadapt` 3' adapter → `bowtie2` rRNA/tRNA/sno/sn depletion → 26–34 nt size-selection → `bowtie2` vs `pc_tx` (`--norc`, sense only) → sorted+indexed BAM. Then `bin/RiboPsiteCounts.py` (pysam): per-read-length **P-site offset** from a 5'-end metagene at annotated start codons, **3-nt periodicity QC**, and **CDS P-site counts** per gene (same ENSG IDs as the RNA arm). `bin/RiboProfiles.py` draws per-transcript RPF coverage along the CDS. `bin/RiboRnaDE_TE.py` does RNA DE, Ribo DE, and **TE = deltaTE** (DESeq2 `assay:condition` interaction) plus the redox panel.

Validation numbers (GSE141013 SRR10533453, U251 Ribo T0): 64.8% transcriptome alignment; P-site offsets 12–13 nt (28–34 nt) / 9 nt (26–27 nt); **3-nt periodicity frame0 = 64.2%** vs 18.2% / 17.6% — clean periodicity. rRNA/tRNA depletion removed ~13% (this study is largely rRNA-depleted at library prep; residual rRNA simply fails to map to the coding transcriptome and is dropped, so CDS counts stay clean).

### One-time reference build (cached under `<dataset>/ribo/ref/`)
```
# contam bowtie2 index (rRNA/tRNA/sno/sn/misc extracted BY BIOTYPE from the GENCODE transcripts FASTA
#   + GtRNAdb cyto tRNAs if reachable) AND pc_tx bowtie2 index + cds_annotation.tsv (from pc_transcripts):
MM=$HOME/micromamba/bin/micromamba ENV=ribo \
  bash bin/BuildRiboRefs.sh <dataset>/ribo/ref \
    RiboSeq/KS2059RNASeq/ref/gencode.v46.transcripts.fa.gz 46
# pc_transcripts is fetched from https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_46/
```

### Ribo toolchain env (kept separate from `ks2059`, which stays read-only)
```
micromamba create -y -n ribo -c conda-forge -c bioconda bowtie2 cutadapt samtools pysam python=3.11 numpy pandas matplotlib scipy
```

### Tool versions (this PC, validated run)
bowtie2 2.5.5 · cutadapt 5.2 · samtools 1.24 · pysam 0.24.0 · salmon 2.4.1 · fastp 1.3.6 · pydeseq2 0.5.4 · GENCODE v46.

## Status
- RNA arm (download → salmon → pydeseq2 DE, incl. paired design) is validated on KS2059 and GSE141013.
- **Ribo arm is validated and hardened on GSE141013** (transcriptome route above). `ProcessRiboSeq.sh` is no longer a scaffold.
- TE (deltaTE interaction) via `RiboRnaDE_TE.py` runs once both RNA and Ribo CDS counts exist for a group.
