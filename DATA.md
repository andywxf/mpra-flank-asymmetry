# Analysis inputs and scope

## Panel agreement

G is the alternate minus reference reporter activity. H is their arithmetic mean. T is a right-minus-left difference at equal distance. The allele itself defines the central background. A larger signed effect need not have a larger absolute magnitude. The two sides follow the fragment coordinate system.

* `derived/published.npz` contains ids, fold, eligible (the paired center mask), G, H_flank and parent (the parental log2 fold-change difference). The six axes of G index element, cell (HepG2, K562), center (0, −15, +15, −30, +30, −45, +45), distance (1 to 5), side (left, right) and substitution class (1 to 3). H_flank is already differenced across sides. Missing entries at unused centers are intentional. Retain only eligible centers and give each available center equal weight within each element.
* `derived/cross.npz` and `derived/barcode_cross.npz` contain ids, fold and T. Its axes index element, cell, center, split, group, distance, class and feature (G, H). These contrasts follow count normalization and replicate separation. The barcode-separated array also exchanges the barcode groups. Each archive carries its own ordering. Join using element_id instead of row number.
* For each center, choose two distances from five for the first panel and two different distances for the second. This yields 15 unordered partitions. Average the sign over nine class pairs per panel and score both assignments to the groups. Equal signs contribute 1, opposite signs 0 and ties 0.5. The sampling unit is the element.
* `derived/data/panel_metrics.tsv` holds the manuscript scores. true_H and pseudo_H refer to HepG2 and true_K and pseudo_K to K562. The suffix H here is a cell label. The scores are percentages. Delta is the paired difference in percentage points. The manuscript Additional file 1 combines these rows with the outer fold and descriptive column names.
* `derived/TERT.tsv` contains primary repeat contrasts at centers 239, 254 and 269 for distances 2–5. The paired and union follow-up summaries are in `derived/data/tert.tsv`. The original GEO series includes GSM3604154 and count records GSM3604284–89 and GSM3604302–07.

## Fitting and uncertainty

The outer fold remains fixed across cells. For the main contrast, audit.py resamples 113 elements 10,000 times with seed 42. The mirror analysis first averages contrasts within a parent fragment. The gain interval uses paired out-of-fold errors and resamples within outer fold. For M1, covariance.py computes training-set moments and maps the fitted correlations to sign agreement. The fit is checked against the calibration table. Its archived uncertainty intervals are used for Fig. 4.

The paired-budget task is A in the historical scripts. Columns 0–29 of the prediction matrix follow distance, side and then class, with the parental contrast in column 30. P3 is ridge regression and P4 pools covariance over class permutations. The reference comparator is selected on the inner folds. In folds.tsv, −1 excludes the outer test elements from tuning. masks.tsv and selection.tsv retain the original task labels and include additional designs for provenance.

## Source history

The supported command is `python run.py`. The scripts in `provenance/` are included to document preprocessing and additional controls. They retain historical import paths, local file checks and experiment numbering. They depend on the original working tree, external archives and intermediate manifests, and are not invoked by this command. Some historical scripts can download large files or write caches under the original project layout.

| Historical source | Analysis |
| --- | --- |
| experiment7_v2 and experiment19_22 | OL50 paired activity, parental contrasts, coverage, local sequence annotations |
| experiment29_31 and experiment32AC | ENCODE aggregation, replicate comparisons and reduced-design checks |
| 32B0, 32B1 and experiment36/32B2–32B3 | Independent library screen, TERT counts and sensitivity analyses |
| experiment33 | Spatial profile, off-center mirrors and mean activity |
| experiment34 | Barcode separation, measurement diagnostics, covariance models and simulations |
| experiment35 | Original prediction experiment including additional mask designs |


The numeric checks in run.py refer to the supported analysis only. See checksums.json for input identities. No participant-level data or original nucleotide sequence libraries are needed for these checks.

