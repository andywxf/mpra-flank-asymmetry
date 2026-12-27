# Recurrent spatial asymmetry in paired saturation mutagenesis maps

Analysis accompanying **Paired saturation mutagenesis maps reveal recurrent spatial asymmetry in allelic effects within human regulatory elements** by Xinfeng Wang.

Two panels sample substitutions at disjoint distances from a variant. For each element, the analysis asks how often they identify the same flank as having the larger signed allelic contrast. The paired comparison uses shifted centers within the same fragment.

## Reproduce the analyses

Use Python 3.13 (tested with 3.13.5 on Windows). From the repository root, in a new virtual environment, run

    python -m pip install -r requirements.txt
    python run.py

For the agreement analysis, covariance fit, TERT check and archive statistics alone, run `python run.py --quick`. Install NumPy, pandas and threadpoolctl at the versions in requirements.txt for this option. The computations run offline. Use standard Python with assertions enabled. The plotting script uses Arial when available. Other fonts can change text placement. No LaTeX installation is needed.

Each entry point writes only under `outputs/`. Repeating the run replaces the generated files there. The entry point verifies the byte digests of all archived inputs before running. Preserve the original line endings in derived tables.

| Script | What it recomputes | Expected output |
| --- | --- | --- |
| agreement.py | Panel signs and agreement for allelic contrast and mean activity. Fits the covariance model on training elements only. | agreement.csv and M1.csv |
| tert.py | Pooled and cross-repeat estimates at the independent TERT locus | TERT.csv |
| audit.py | Element bootstrap, matched sample, mirror contrasts, panel masks, folds, prediction gain and interval from archived summaries | audit.json |
| predict.py | Nested fitting and evaluation at paired budgets of 2, 4, 6 and 8 contrasts. Tests per-element errors at budget 6 and summary errors at all four budgets. | prediction/ |
| figures.py | Manuscript Figs. 1–5 from frozen figure inputs, including interval estimates | pdf/, png/, preview/ |

## Expected results

* Published maps, 113 elements. Agreement is 62.06% at the variant and 53.65% at shifted centers. The difference is 8.41 percentage points (95% bootstrap interval 5.27 to 11.59).
* Separate replicates, 111 elements. Observed difference 8.16 points, held-out M1 prediction 7.10. Separating replicates and barcodes leaves 102 elements with a difference of 6.70 points.
* Mirror comparisons give 21.65 points after averaging within 11 parent fragments. The independent reduced TERT design gives pooled differences of +66.67 and −16.67 points in SF7996 and HEK293T cells.
* At six observed contrasts plus the parental measurement, P4 reduces mean squared error by 5.56% relative to the selected comparator. The comparator was ridge regression in all five outer folds.

## Scope and data sources

The runnable analysis begins with derived contrasts and the archived element assignment. The original count files, barcode maps, sequence collections and third-party datasets are not redistributed. The figure scripts use fixed tables so that the published rendering can be inspected separately from model fitting. The entry point does not repeat raw-read processing or every secondary bootstrap or simulation. See [input definitions and provenance](DATA.md) for the boundary between recalculation and summary checks.

* [Siraj, Zenodo record 15297965](https://doi.org/10.5281/zenodo.15297965) for OL50 saturation maps, annotation tables and parental activity.
* ENCODE count files [ENCFF526SMM](https://www.encodeproject.org/files/ENCFF526SMM/) and [ENCFF769XOF](https://www.encodeproject.org/files/ENCFF769XOF/), and [barcode map ENCFF658STL](https://www.encodeproject.org/files/ENCFF658STL/).
* [Kircher et al., GEO GSE126550](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE126550) for the independent promoter analysis.
* [JASPAR 2022](https://doi.org/10.1093/nar/gkab1113) for motif annotations.

When referencing this work, cite Xinfeng Wang and the manuscript title above, identify the repository commit used and cite the original data sources. No publication DOI is asserted here.

