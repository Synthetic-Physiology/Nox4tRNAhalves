# Nox4tRNAhalves

Code for the paper on Nox4 overexpression, tRNA halves (tiRNAs) and codon decoding in human cells. The paper compares three perturbations side by side: Nox4 overexpression in HEK293 cells (own data), H₂O₂ in HeLa cells (GEO GSE113171) and 5 Gy irradiation in U251 cells (GEO GSE141013).

## Folders

- `Figures/` holds one Jupyter notebook per figure panel. The 12 tables the notebooks plot from are on Zenodo, https://doi.org/10.5281/zenodo.25686018. Put them into `Figures/`, next to the notebooks; each notebook then runs on its own. This is the quickest way to check or restyle a figure.
- `Analyses/` holds the Python scripts that make those tables from the processed Ribo-seq and RNA-seq data, including the per-codon fits of the decoding rates. File names follow `NameOfAnalysis_NNN.py`. The number NNN links a script to its tables (`..._NNN.csv`) and to the panels it feeds (`..._NNNa.ipynb`, `..._NNNb.ipynb`, …).
- `Pipeline/` holds the read processing: download, adapter trimming, removal of rRNA and tRNA reads, footprint alignment, P-site assignment, RNA-seq quantification and differential expression. See `Pipeline/README.md`.

## Figures and their notebooks

| Figure | Notebooks in `Figures/` |
|---|---|
| Figure 1 | TrnaFragmentsThreeTreatments_186a, _186b; ContaminantReadsThreeTreatments_192a, _192b |
| Figure 2 | TrnaFragmentsThreeTreatments_186c, _186d; DecodingAndEnzymesThreeTreatments_200f, _200g |
| Figure 3 | Paper1FigurePanels_187a, _187d; DecodingAndEnzymesThreeTreatments_200a, _200b |
| Figure 4 | Nox4RedoxDpiEffect_201a, _201b |
| Figure 5 | Paper1FigurePanels_187e |
| Figure 6 | Paper1FigurePanels_187g, _187h; StressMarkersThreeTreatments_202a |
| Figure S1 | Paper1SupplementPanels_188h |
| Figure S2 | TrnaFragmentsThreeTreatments_186i, _186e |
| Figure S3 | Paper1SupplementPanels_188a |
| Figure S4 | TrnaFragmentsThreeTreatments_186g, _186f |
| Figure S5 | Paper1SupplementPanels_188b, _188c |
| Figure S6 | Paper1SupplementPanels_188d |
| Figure S7 | Paper1FigurePanels_187i |
| Figure S8 | TrnaFragmentsHelaH2o2_181c, _181d |
| Figure S9 | TrnaNucleasesThreeTreatments_189c |
| Figure S10 | Paper1SupplementPanels_188e; DecodingAndEnzymesThreeTreatments_200e |
| Figure S11 | SplitBoxCodonsThreeTreatments294_199a, _199b |
| Figure S12 | Paper1SupplementPanels_188f, _188g |
| Figure S13 | QueuosineCodonEnding_204a, _204b |
| Figure S14 | CollidedShareByLength_203a, _203b |

Figure numbers refer to the manuscript as submitted to Antioxidants. Some notebooks and tables carry "Paper1" in their names; this is the internal project name, kept because the tables on Zenodo have the same names.

## Running

Download the 12 tables from Zenodo (https://doi.org/10.5281/zenodo.25686018) into `Figures/`. The notebooks were tested with Python 3.13 and the package versions in `requirements.txt`:

```
pip install -r requirements.txt
cd Figures
jupyter nbconvert --to notebook --execute --inplace Paper1FigurePanels_187a.ipynb
```

Each notebook writes its panel as a PNG (600 dpi) into the same folder. The figures use the font Aptos if it is installed and Arial otherwise. All 41 notebooks were rerun from this folder before upload. Repeated runs give pixel-identical figures.

The scripts in `Analyses/` and `Pipeline/` read the raw and processed data, which are not part of this repository. Their paths are relative to one data folder, the folder that contains `Ribomodel/`, `RiboSeq/` and the other data folders named in the scripts. Run the scripts from that folder.

## Data

- Source tables of all figure panels: Zenodo, https://doi.org/10.5281/zenodo.25686018.
- U251, 5 Gy irradiation: GEO GSE141013 (Choudhary et al. 2020).
- HeLa, 60 µM H₂O₂: GEO GSE113171 (Rendleman et al. 2018).
- HEK293 with Nox4 overexpression: to be deposited; the accession will be added here.

## Per-codon fits

The decoding rate of every codon was fitted per mRNA profile with a stochastic simulation of ribosome traffic (`RandomSetBothCellLines_128Hek293Fit.py` for HEK293 and U251, `HelaPerCodonFit_199Fit.py` for HeLa). The simulation itself comes from trident-ribo by Falk Herwig (formerly riboPy; Zenodo DOI [to be added]), which is not included here. The scripts load it under its former name riboPy. The HeLa values in the figures come from the 294 of 300 mRNAs whose fits were complete at submission. The trident-ribo fits were computed on the Trillium supercomputer of the Digital Research Alliance of Canada, operated by SciNet at the University of Toronto.

## Licence and use of AI

The code is released under the MIT licence (`LICENSE`). The code was written with the assistance of Claude (Anthropic). The authors reviewed the code and its results and take full responsibility for them.
