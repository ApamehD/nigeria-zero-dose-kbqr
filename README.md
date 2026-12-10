# Kumaraswamy–binomial quantile regression for survey proportions

Code and data for the paper

> Dongnaan, G.A., Nwankwo, K.C. and Ibrahim, R. *A Kumaraswamy–binomial quantile regression for survey proportions, with an application to zero-dose children in Nigeria.* Submitted to the Journal of Statistical Modelling: Theory and Applications.

The model treats a survey count as binomial given a latent proportion, and the latent proportion as Kumaraswamy with its τ-quantile linked to covariates through the logit. The application models the share of children aged 12–23 months who received no vaccination in Nigeria's 36 states and the FCT, from the 2013, 2018 and 2023–24 Nigeria Demographic and Health Surveys.

## Layout

| Path | Content |
|---|---|
| `code/kbqr.py` | The model: likelihood by quadrature on the logit scale, exact score (Fisher's identity), cluster-robust sandwich, posterior of the latent proportions, randomised quantile residuals, and the competitors (KwQR, binomial GLM, beta-binomial regression) |
| `code/00_data.py` | Builds `data/analysis.csv` from the DHS API extract (effective sample size n/δ) |
| `code/01_properties.py` | Numerical checks: pmf against the exact sum, moments against Monte Carlo, sign of the Jacobian (identifiability), score against numerical derivatives → `output/checks.json` |
| `code/02_simulation.py` | Monte Carlo study on the application's design (`python 02_simulation.py 500 2`) → `output/sim_raw.json` |
| `code/03_application.py` | Covariate screening, main fit, shape sub-models, other quantile levels, competitors, diagnostics, leave-one-state-out, design-effect sensitivity, state estimates → `output/app_*` |
| `code/04_figures.py` | Figures 1–4 → `figures/` |
| `code/06_spatial_check.py` | Moran's I of the residuals over 200 randomisations, with and without a northern-zone indicator → `output/app_spatial.json` |
| `code/05_tables.py` | LaTeX tables and every number quoted in the paper → `manuscript/numbers.tex`, `manuscript/tab_*.tex` |
| `code/07_flatten.py` | Writes the single-file LaTeX source for submission |
| `build.sh` | Compiles the manuscript with pdflatex |
| `data/raw/` | DHS API state indicators (2013, 2018, 2023–24); state adjacency and simplified boundaries from the OCHA COD-AB dataset on HDX |
| `manuscript/` | LaTeX source in the JSMTA template |

Run the scripts in numeric order from the `code` folder (03 before 02, since the simulation takes its true values from the application fit). They need Python 3.9+ with numpy, scipy, pandas and matplotlib. The application takes about 25 minutes and the simulation about 75 minutes on two cores.

## Data sources

- The DHS Program Indicator Data API, ICF, <https://api.dhsprogram.com> (indicators `CH_VACC_C_NON`, `ED_EDUC_W_SEH`, `RH_DELP_C_DHF`, `RH_ANCN_W_N4P`, `HC_WIXQ_P_LOW`, `ED_MDIA_W_N3M`, with unweighted denominators).
- Nigeria Demographic and Health Surveys 2013, 2018 and 2023–24: National Population Commission, Federal Ministry of Health and Social Welfare, and ICF.
- Nigeria subnational administrative boundaries (COD-AB), UN OCHA, Humanitarian Data Exchange.

## Licence

Code: MIT. The DHS indicator values remain subject to the DHS Program's terms of use.
