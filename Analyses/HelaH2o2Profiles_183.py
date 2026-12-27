"""183 — per-codon P-site profiles of the 12 HeLa H2O2 Ribo-seq libraries (GSE113171; 0, 1, 4, 8 h, replicates 1-3), made with the
genome-wide profile builder of 006/047 unchanged except for the inputs: BAMs and offsets from HelaH2o2RiboAlign_183.sh, one principal transcript
per gene, per library (no replicate summing), read lengths 26-34. RNA-seq of these libraries is not used here (RNA_TPM and RpfRNA left empty).
Output: HelaH2o2Profiles_183.csv(.gz). Env: WSL micromamba run -n ribo python HelaH2o2Profiles_183.py.
Original docstring of the builder follows.
Gse141013GenomeProfiles_006 — genome-wide version of 001: per-codon P-site profiles (rawRPF) on ONE principal
transcript per gene, PER SAMPLE (no replicate summing), plus per-sample RPF/RNA (RpfRNA), for all 17 GSE141013
Ribo samples and every protein-coding gene with footprints.

Same rules as 001 (see its docstring), so the 29 panel rows of 006 reproduce 001:
  principal transcript = complete CDS (ATG, stop, length % 3 == 0) with most in-CDS P-sites over all runs;
  a footprint on another transcript of the gene (or of a pool member: TUBA1B/1C onto the TUBA1A anchor) is
  projected onto the principal only if its sequence occurs exactly once there; P-site = start + 1 + offset[run][L],
  read length 26-34, primary alignments only; RpfRNA = rawRPF_CPM / RNA_TPM (gene-level salmon TPM).
  TUBA1B and TUBA1C are ALSO reported as genes of their own (without pooling).
  Genes without any complete-CDS transcript use their best incomplete one (principal_complete = False).

Two stages, both resumable:
  1. per run, stream the BAM once and count alignments per (transcript, start, read length) ->
     Gse141013GenomeCache_006/AlignmentCounts<run>.npz (skipped when present). 8 runs in parallel.
  2. per gene, build profiles from the 17 count tables (fork workers share them read-only).
Test: Gse141013GenomeProfilesTest_006.py checks the row ranges, the projection and the output against 001.

Output:
  Gse141013GenomeProfiles_006.csv     one row per gene x Ribo sample, counts and RpfRNA, no profile (small)
  Gse141013GenomeProfiles_006.csv.gz  the same rows plus rawRPF_codon_profile (comma-joined counts per codon)
  Gse141013GenomeProfiles_006.log     progress (written by the runner Gse141013GenomeProfiles_006.sh)

Env: WSL `micromamba run -n ribo python Gse141013GenomeProfiles_006.py`, started as a Windows Scheduled Task.
"""
import os, re, gzip, json, time, collections
import multiprocessing as mp
import numpy as np, pandas as pd, pysam

ROOT = "Ribomodel"
BASE = f"{ROOT}/RiboSeq/GSE113171"
RNA = f"{ROOT}/RiboSeq/KS2059RNASeq"
REF = f"{ROOT}/RiboSeq/GSE141013/ribo/ref/gencode.v46.pc_transcripts.fa.gz"
TX2GENE = f"{ROOT}/RiboSeq/KS2059RNASeq/ref/tx2gene.tsv"
HERE = f"{ROOT}/Nox4tRNA/Nox4tRNAAnalyses"
CACHE = f"{HERE}/HelaH2o2GenomeCache_183"
OUT_CSV, OUT_GZ = f"{HERE}/HelaH2o2Profiles_183.csv", f"{HERE}/HelaH2o2Profiles_183.csv.gz"
LMIN, LMAX = 26, 34
POOLS = {"TUBA1A": ["TUBA1A", "TUBA1B", "TUBA1C"]}      # as in 001
STOPS = {"TAA", "TAG", "TGA"}
N_PROC = 8

match = pd.read_csv(f"{HERE}/HelaH2o2RiboRnaMatch_183.tsv", sep="\t", dtype={"run_accession_rna": str}, keep_default_na=False)
qc = pd.read_csv(f"{BASE}/results/ribo_qc.tsv", sep="\t").set_index("run")
match = match[match["run_accession_ribo"].apply(lambda r: os.path.exists(f"{BASE}/ribo/{r}/Aligned.bam"))]
RUNS = list(match["run_accession_ribo"])
OFF = {}                                                 # run -> offset array indexed by read length
for r in RUNS:
    o = np.full(LMAX + 1, 12, dtype=np.int64)
    for k, v in json.loads(qc.loc[r, "offsets"]).items():
        o[int(k)] = int(v)
    OFF[r] = o


# ---------------------------------------------------------------- stage 1: one pass per BAM
def count_run(run):
    path = f"{CACHE}/AlignmentCounts{run}.npz"
    if os.path.exists(path):
        return run, "cached"
    t0 = time.time()
    bam = pysam.AlignmentFile(f"{BASE}/ribo/{run}/Aligned.bam", "rb")
    keys = []
    buf = np.empty(1 << 20, dtype=np.int64); n = 0
    for a in bam.fetch(until_eof=True):
        if a.is_unmapped or a.is_secondary or a.is_supplementary:
            continue
        L = a.query_length
        if L < LMIN or L > LMAX:
            continue
        buf[n] = (a.reference_id << 28) | (a.reference_start << 6) | L; n += 1
        if n == len(buf):
            keys.append(buf.copy()); n = 0
    keys.append(buf[:n].copy()); bam.close()
    u, c = np.unique(np.concatenate(keys), return_counts=True)
    tmp = path[:-4] + ".tmp.npz"
    np.savez(tmp, tid=(u >> 28).astype(np.int32), start=((u >> 6) & ((1 << 22) - 1)).astype(np.int32),
             L=(u & 63).astype(np.int8), n=c.astype(np.int32))
    os.replace(tmp, path)
    return run, f"{c.sum()} reads, {len(u)} keys, {time.time() - t0:.0f}s"


# ---------------------------------------------------------------- transcripts (in BAM reference order)
def load_transcripts():
    bam = pysam.AlignmentFile(f"{BASE}/ribo/{RUNS[0]}/Aligned.bam", "rb")
    tid_of = {name.split("|")[0].split(".")[0]: i for i, name in enumerate(bam.references)}
    bam.close()
    TX = {}
    with gzip.open(REF, "rt") as fh:
        hdr, buf = None, []

        def flush():
            if hdr is None:
                return
            f = hdr.split("|"); m = re.search(r"CDS:(\d+)-(\d+)", hdr); e = f[0].split(".")[0]
            if not m or e not in tid_of:
                return
            seq = "".join(buf).upper(); cs, ce = int(m.group(1)), int(m.group(2)); cds = seq[cs - 1:ce]
            TX[e] = dict(tid=tid_of[e], sym=f[5], ensg=f[1].split(".")[0], seq=seq, cs=cs, ce=ce,
                         complete=len(cds) % 3 == 0 and cds[:3] == "ATG" and cds[-3:] in STOPS)
        for line in fh:
            if line.startswith(">"):
                flush(); hdr, buf = line[1:].strip(), []
            else:
                buf.append(line.strip())
        flush()
    return TX


# globals for the fork workers, set by setup_stage2() before the pool starts
TX, CNT, GENES, TPM, OFFS_TID = {}, {}, {}, {}, {}
T2G = CS = CE = None
TX_SEQ_BY_TID, MATCH_ROWS = [], []


def setup_stage2():
    """Load transcripts, count tables, row ranges and RNA TPM; return the list of (gene, pool members)."""
    global TX, CNT, T2G, CS, CE, TX_SEQ_BY_TID, MATCH_ROWS, OFFS_TID
    TX = load_transcripts()
    ntid = max(t["tid"] for t in TX.values()) + 1
    CS = np.zeros(ntid, dtype=np.int64); CE = np.full(ntid, -1, dtype=np.int64)   # CE -1: never in CDS
    TX_SEQ_BY_TID = [""] * ntid
    for e, t in TX.items():
        CS[t["tid"]], CE[t["tid"]], TX_SEQ_BY_TID[t["tid"]] = t["cs"], t["ce"], t["seq"]
    GENES.clear()
    for e, t in TX.items():
        GENES.setdefault(t["sym"], []).append(e)
    CNT = {r: dict(np.load(f"{CACHE}/AlignmentCounts{r}.npz")) for r in RUNS}
    # Row range of every transcript id in each run's tid-sorted count table, computed once per run. Calling
    # np.searchsorted per transcript with a Python int converts the whole int32 column to int64 on every call
    # (16 ms each), which made stage 2 take hours.
    OFFS_TID = {r: np.searchsorted(CNT[r]["tid"], np.arange(ntid + 1, dtype=np.int32)) for r in RUNS}
    T2G = pd.read_csv(TX2GENE, sep="\t", header=None, names=["tx", "ensg", "sym"])
    for rr in match["run_accession_rna"]:
        TPM[rr] = pd.Series(dtype=float)   # 183: no RNA-seq used
    MATCH_ROWS = [m for _, m in match.iterrows()]
    return [(g, POOLS.get(g, [g])) for g in GENES]


def rows_for(tids):
    """Concatenate the count rows of the given transcript ids, per run."""
    out = {}
    for run in RUNS:
        c = CNT[run]; o = OFFS_TID[run]; parts = []
        for t in tids:
            i, j = o[t], o[t + 1]
            if j > i:
                parts.append(np.arange(i, j))
        idx = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
        out[run] = (c["tid"][idx].astype(np.int64), c["start"][idx].astype(np.int64),
                    c["L"][idx].astype(np.int64), c["n"][idx].astype(np.int64))
    return out


def in_cds_codon(tid, start, L, off, cs, ce):
    ps = start + 1 + off[L]
    ok = (ps >= cs) & (ps <= ce)
    return ok, (ps - cs) // 3


def project_keys(allk, pseq):
    """Start on the principal sequence for each (tid, start, L) key, or -1 unless the read's sequence occurs
    exactly once there. One lookup table per read length (sequence -> position, -1 if repeated) replaces a
    str.find scan of the principal sequence per key."""
    s2u = np.full(len(allk), -1, dtype=np.int64)
    where = {}
    for i, k in enumerate(allk):
        L = int(k & 63)
        if L not in where:
            w = {}
            for p in range(len(pseq) - L + 1):
                sub = pseq[p:p + L]
                w[sub] = -1 if sub in w else p
            where[L] = w
        st = int((k >> 6) & ((1 << 22) - 1))
        s2u[i] = where[L].get(TX_SEQ_BY_TID[k >> 28][st:st + L], -1)
    return s2u


def one_gene(item):
    gene, members = item
    txs = [e for e in GENES[gene] if TX[e]["sym"] in members] if gene not in POOLS else \
        [e for m in members for e in GENES.get(m, [])]
    own = [e for e in txs if TX[e]["sym"] == gene]
    cand = [e for e in own if TX[e]["complete"]] or own
    if not cand:
        return []
    tids = sorted(TX[e]["tid"] for e in txs)
    R = rows_for(tids)
    ctid = np.array([TX[e]["tid"] for e in cand])
    tot = collections.Counter()
    for run in RUNS:
        t, s, L, n = R[run]
        ok, _ = in_cds_codon(t, s, L, OFF[run], CS[t], CE[t])
        for e, tid in zip(cand, ctid):
            tot[e] += int(n[ok & (t == tid)].sum())
    pr = max(cand, key=lambda e: (tot[e], TX[e]["ce"] - TX[e]["cs"]))
    P = TX[pr]; ptid = P["tid"]; nc = (P["ce"] - P["cs"]) // 3 + 1; pseq = P["seq"]   # +1: partial last codon of an incomplete CDS
    if sum(tot.values()) == 0:
        return []
    # projection of non-principal keys, once per unique (tid, start, L) over all runs
    allk = np.concatenate([(R[r][0] << 28) | (R[r][1] << 6) | R[r][2] for r in RUNS])
    allk = np.unique(allk[(allk >> 28) != ptid])
    s2u = project_keys(allk, pseq)
    ensgs = sorted({TX[e]["ensg"] for e in txs})
    gtx = T2G.loc[T2G["ensg"].isin(ensgs), "tx"].unique()
    out = []
    for m in MATCH_ROWS:
        run, rna = m["run_accession_ribo"], m["run_accession_rna"]; off = OFF[run]
        t, s, L, n = R[run]
        ok_own, _ = in_cds_codon(t, s, L, off, CS[t], CE[t])
        gene_cds = int(n[ok_own].sum())
        prof = np.zeros(nc, dtype=np.int64)
        isp = t == ptid
        okp, kp = in_cds_codon(t[isp], s[isp], L[isp], off, P["cs"], P["ce"])
        np.add.at(prof, kp[okp], n[isp][okp]); n_direct = int(n[isp][okp].sum())
        oth = ~isp
        if oth.any():
            k = (t[oth] << 28) | (s[oth] << 6) | L[oth]
            s2 = s2u[np.searchsorted(allk, k)]
            placed = s2 >= 0
            ok2, k2 = in_cds_codon(t[oth], np.where(placed, s2, 0), L[oth], off, P["cs"], P["ce"])
            ok2 &= placed
            np.add.at(prof, k2[ok2], n[oth][ok2]); n_proj = int(n[oth][ok2].sum())
            n_lost = int(n[oth][ok_own[oth] & ~ok2].sum())
        else:
            n_proj = n_lost = 0
        rna_tpm = np.nan   # 183: no RNA-seq used
        rpf_cpm = gene_cds / qc.loc[run, "n_in_cds"] * 1e6
        out.append(dict(gene=gene, principal_ENST=pr, principal_complete=P["complete"], ENSG=";".join(ensgs), n_codons=nc,
                        run_ribo=run, run_rna=rna, cell_line=m["cell_line"], timepoint=m["timepoint"],
                        replicate=int(m["replicate"]), psites_profile=int(prof.sum()), psites_direct=n_direct,
                        psites_projected=n_proj, psites_lost=n_lost, gene_psites_cds=gene_cds,
                        zero_frac=float((prof == 0).mean()), rawRPF_CPM=rpf_cpm, RNA_TPM=rna_tpm,
                        RpfRNA=np.nan,
                        rawRPF_codon_profile=",".join(map(str, prof))))
    return out


if __name__ == "__main__":
    t00 = time.time()
    os.makedirs(CACHE, exist_ok=True)
    with mp.get_context("fork").Pool(N_PROC) as pool:
        for run, msg in pool.imap_unordered(count_run, RUNS):
            print("stage 1", run, msg, flush=True)
    print(f"stage 1 done {time.time() - t00:.0f}s", flush=True)

    items = setup_stage2()
    print(f"{len(TX)} transcripts, {len(items)} genes, loaded in {time.time() - t00:.0f}s", flush=True)

    rows, n_done = [], 0
    with mp.get_context("fork").Pool(N_PROC) as pool:
        for out in pool.imap_unordered(one_gene, items, chunksize=4):
            rows += out; n_done += 1
            if n_done % 1000 == 0:
                print(f"stage 2 {n_done}/{len(items)} genes {time.time() - t00:.0f}s", flush=True)
    d = pd.DataFrame(rows)
    d = d[d.groupby("gene").gene_psites_cds.transform("sum") > 0].sort_values(["gene", "run_ribo"])
    d.to_csv(OUT_GZ + ".tmp", index=False, compression="gzip"); os.replace(OUT_GZ + ".tmp", OUT_GZ)
    d.drop(columns="rawRPF_codon_profile").to_csv(OUT_CSV, index=False)
    print(f"wrote {d.gene.nunique()} genes, {len(d)} rows, total {time.time() - t00:.0f}s", flush=True)
