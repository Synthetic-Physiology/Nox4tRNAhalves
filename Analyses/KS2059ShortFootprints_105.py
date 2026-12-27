"""105: short footprints (20-22 nt, ribosomes with an empty A site) against normal footprints (28-31 nt) in KS2059, Nox4 against
control, per A-site codon and per gene; comparison with the elongation-rate changes of the Decodon fits.

Why (user 2026-10-08; Ma et al. 2025 bioRxiv 10.1101/2025.04.17.648825; Wu et al. 2019 Mol Cell): ribosomes waiting for a charged
tRNA protect about 21 nt, elongating ribosomes 28-30 nt. The KS2059 libraries (small-RNA RA3 protocol) keep both populations (raw reads
of XN24114034: a peak at 20-21 nt besides 28-31 nt); the production pipeline keeps only 26-34 nt. Short reads aligned by
KS2059ShortFootprints_104.sh (19-23 nt), normal reads from the production BAMs (RiboSeq/KS2059RiboSeq/ribo/<run>/Aligned.bam).
Steps per library: P-site offset per read length from the 5' ends around annotated start codons (as RiboPsiteCounts.py: the most
frequent 5'-end position 8-20 nt upstream of the start codon); 3-nt periodicity (share of P sites in frame 0/1/2) per length; A-site
codon = P-site codon + 1, codons 15 to 6 before the stop; counts of short (20-22 nt) and normal (28-31 nt) footprints per A-site codon
type and per gene. The short share per codon type = short / (short + normal) at that codon type, as log2 ratio to the library-wide
short share.
Runs in WSL (pysam): micromamba run -n ribo python KS2059ShortFootprints_105.py. Output: KS2059ShortFootprints_105.csv (kind length,
offset, frame, codon, gene).
"""
import collections, gzip, os, re
import numpy as np, pandas as pd, pysam
BASE = "Ribomodel"; A = f"{BASE}/Nox4tRNAAnalyses"; os.chdir(A)
FA = f"{BASE}/RiboSeq/GSE141013/ribo/ref/gencode.v46.pc_transcripts.fa.gz"
RUNS = {"XN24114034": ("Nox4", 1), "XN24114035": ("Nox4", 2), "XN24114036": ("Nox4", 3), "XN24114037": ("control", 1), "XN24114038": ("control", 2), "XN24114039": ("control", 3)}
SEQ = {}
with gzip.open(FA, "rt") as h:
    name, s = None, []
    for line in h:
        if line.startswith(">"):
            if name:
                SEQ[name] = "".join(s)
            name = line[1:].strip(); s = []
        else:
            s.append(line.strip())
    if name:
        SEQ[name] = "".join(s)
rows = []
for run, (cond, rep) in RUNS.items():
    for kind, path, lens in (("short", f"KS2059ShortFootprints_104/{run}.short.bam", range(19, 24)), ("normal", f"{BASE}/RiboSeq/KS2059RiboSeq/ribo/{run}/Aligned.bam", range(26, 35))):
        bam = pysam.AlignmentFile(path, "rb"); info = {}
        for i, nm in enumerate(bam.references):
            m = re.search(r"CDS:(\d+)-(\d+)", nm)
            if m:
                f = nm.split("|"); info[i] = (f[5], int(m.group(1)), int(m.group(2)), nm)
        hist = collections.defaultdict(collections.Counter)
        for r in bam.fetch(until_eof=True):
            if r.is_unmapped or r.is_secondary or r.is_supplementary or r.reference_id not in info:
                continue
            L = r.query_length; d = (r.reference_start + 1) - info[r.reference_id][1]
            if L in lens and -30 <= d <= 30:
                hist[L][d] += 1
        off = {}
        for L in lens:
            hh = hist.get(L, {}); best = max(range(-20, -7), key=lambda d: hh.get(d, 0)) if hh else -12
            off[L] = -best if hh and hh.get(best, 0) > 0 else 12
            rows.append(dict(kind="offset", run=run, condition=cond, replicate=rep, library=kind, length=L, offset=off[L], start_reads=int(sum(hh.values()))))
        bam.reset()
        frames = collections.defaultdict(collections.Counter); codon = collections.Counter(); gene = collections.Counter()
        for r in bam.fetch(until_eof=True):
            if r.is_unmapped or r.is_secondary or r.is_supplementary or r.reference_id not in info:
                continue
            L = r.query_length
            if L not in off:
                continue
            sym, cs, ce, nm = info[r.reference_id]; p = r.reference_start + 1 + off[L]
            if not (cs <= p <= ce):
                continue
            fr = (p - cs) % 3; frames[L][fr] += 1
            k = (p - cs) // 3; ncod = (ce - cs + 1) // 3
            if fr != 0 or k < 15 or k > ncod - 7:
                continue
            seq = SEQ.get(nm)
            if seq is None:
                continue
            a0 = cs - 1 + 3 * (k + 1); cA = seq[a0:a0 + 3]
            use = (kind == "short" and 20 <= L <= 22) or (kind == "normal" and 28 <= L <= 31)
            if use and len(cA) == 3:
                codon[cA] += 1; gene[sym] += 1
        for L, c in frames.items():
            t = sum(c.values()); rows.append(dict(kind="frame", run=run, condition=cond, replicate=rep, library=kind, length=L, reads=t, frame0=c[0] / t, frame1=c[1] / t, frame2=c[2] / t))
        for cA, n in codon.items():
            rows.append(dict(kind="codon", run=run, condition=cond, replicate=rep, library=kind, codon=cA.replace("T", "U"), count=n))
        for g, n in gene.items():
            rows.append(dict(kind="gene", run=run, condition=cond, replicate=rep, library=kind, gene=g, count=n))
        print(run, kind, "offsets", off, "codon reads", sum(codon.values()), flush=True)
    lt = pd.read_csv(f"KS2059ShortFootprints_104/{run}.lengths.tsv", sep="\t", header=None, names=["length", "reads"])
    for r in lt.itertuples():
        if 15 <= r.length <= 45:
            rows.append(dict(kind="length", run=run, condition=cond, replicate=rep, length=int(r.length), reads=int(r.reads)))
pd.DataFrame(rows).to_csv("KS2059ShortFootprints_105.csv", index=False)
print("written")
