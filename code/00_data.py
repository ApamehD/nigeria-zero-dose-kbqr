"""Build the analysis file from the DHS Program API extract.

Input : data/raw/dhs_api_states_2013_2018_2024.csv  (37 states x 3 rounds, values in %)
Output: data/analysis.csv

Effective sample size m_i = round(n_i / deff), with n_i the unweighted number of
children aged 12-23 months in the state-round and deff the assumed design effect
(2 by default; the sensitivity analysis varies it). The effective count of
zero-dose children is y_i = round(m_i * p_i), p_i the published proportion.
"""
import os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFF = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0

NORTH = {"Adamawa", "Bauchi", "Borno", "Gombe", "Taraba", "Yobe", "Jigawa", "Kaduna",
         "Kano", "Katsina", "Kebbi", "Sokoto", "Zamfara"}   # North-East and North-West zones


def build(deff=DEFF):
    d = pd.read_csv(os.path.join(ROOT, "data", "raw", "dhs_api_states_2013_2018_2024.csv"))
    d["p_zd"] = d.CH_VACC_C_NON / 100.0                 # zero-dose proportion
    d["m"] = np.maximum(np.round(d.vac_nu / deff), 2).astype(int)
    d["y"] = np.round(d.p_zd * d.m).astype(int)
    d["edu"] = d.ED_EDUC_W_SEH / 10.0                   # per 10 percentage points
    d["fac"] = d.RH_DELP_C_DHF / 10.0
    d["anc"] = d.RH_ANCN_W_N4P / 10.0
    d["pool"] = d.HC_WIXQ_P_LOW / 10.0
    d["nomedia"] = d.ED_MDIA_W_N3M / 10.0
    d["north"] = d.state.isin(NORTH).astype(float)
    d["y18"] = (d.year == 2018).astype(float)
    d["y24"] = (d.year == 2024).astype(float)
    return d


if __name__ == "__main__":
    d = build()
    d.to_csv(os.path.join(ROOT, "data", "analysis.csv"), index=False)
    print(d.shape, "deff", DEFF, "m range", d.m.min(), d.m.max(), "zeros", int((d.y == 0).sum()))
