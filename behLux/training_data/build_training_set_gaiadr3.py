"""Build the training set (section 1 of find_training_and_test_data.ipynb) as a
standalone script, for Gaia DR3.

Mirrors that notebook's section 1 exactly: same SDSS-V cuts, same cross-match,
same giants/dwarfs cuts and error cuts, same median-imputation with the 9999
error flag. The only thing skipped is the manual Gaia AIP round trip (write a
VOTable of source_ids, upload it by hand, query gaiadr3.rvs_mean_spectrum,
download the result) -- this reads `training_set_RVS_raw.xml` directly, since
that file is already on disk from having done that round trip previously.

Requires, in DATA_DIR: astraAllStarASPCAP-0.7.fits, gaia_IDs_and_colors.csv,
training_set_RVS_raw.xml.

Output: training_set_{giants,dwarfs}_gaiadr3.pkl -- same columns as the
notebook produces, just not written to training_set_{giants,dwarfs}.pkl so
this doesn't silently overwrite what's already there.
"""

import pathlib

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.table import QTable, Table

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATA_DIR = pathlib.Path(__file__).resolve().parents[2] / "data"

ASPCAP_FITS = DATA_DIR / "astraAllStarASPCAP-0.7.fits"
GAIA_IDS_COLORS_CSV = DATA_DIR / "gaia_IDs_and_colors.csv"
TRAINING_RVS_XML = DATA_DIR / "training_set_RVS_raw.xml"

SDSS_SNR_MIN = 200
E_FE_H_MAX = 0.1
E_MG_H_MAX = 0.1

OUT_GIANTS = DATA_DIR / "training_set_giants_gaiadr3.pkl"
OUT_DWARFS = DATA_DIR / "training_set_dwarfs_gaiadr3.pkl"

GIANT_IMPUTE_COLS = ["teff", "logg", "n_h", "mg_h", "si_h", "fe_h", "ni_h", "ca_h", "ce_h", "m_h_atm", "alpha_m_atm"]
DWARF_IMPUTE_COLS = ["teff", "logg", "n_h", "mg_h", "si_h", "fe_h", "ni_h", "ca_h", "m_h_atm", "alpha_m_atm"]


# ---------------------------------------------------------------------------
# 1. Import SDSS data, apply filters
# ---------------------------------------------------------------------------
def table_to_pandas(fn):
    """Drop multi-dimensional columns (pandas can't hold them), keep the rest."""
    data = fits.open(fn)
    tbl = QTable(data[2].data)
    cols = [c for c in tbl.columns if np.size(tbl[c][0]) == 1]
    dropped = [c for c in tbl.columns if c not in cols]
    print(f"dropping multi-dim columns: {dropped}")
    return tbl[cols].to_pandas()


def load_sdss_catalog(fn=ASPCAP_FITS, snr_min=SDSS_SNR_MIN):
    df = table_to_pandas(fn)
    df = df[df["snr"] >= snr_min]
    df = df[df["gaia_dr3_source_id"] > 0]
    df = df[(df["e_fe_h"] < E_FE_H_MAX) & (df["e_mg_h"] < E_MG_H_MAX)]
    df = df.sort_values("snr", ascending=False)
    df = df.drop_duplicates(subset="gaia_dr3_source_id", keep="first")
    print(f"number of stars in SDSS = {len(df)}")
    return df


# ---------------------------------------------------------------------------
# 2. Import Gaia data (IDs + colors), already downloaded
# ---------------------------------------------------------------------------
def load_gaia_ids_and_colors(fn=GAIA_IDS_COLORS_CSV):
    gaia_df = pd.read_csv(fn)
    print(f"number of stars in gaia = {len(gaia_df)}")
    return gaia_df


# ---------------------------------------------------------------------------
# 3. Cross match, then bring in the already-downloaded RVS spectra
# ---------------------------------------------------------------------------
def cross_match(gaia_df, df_sdss5):
    training_set = gaia_df.merge(
        df_sdss5, left_on="source_id", right_on="gaia_dr3_source_id", how="inner"
    )
    print(f"number of stars in both gaia and sdss so far = {len(training_set)}")
    return training_set


def load_training_rvs(fn=TRAINING_RVS_XML):
    t = Table.read(fn, format="votable")
    rvs_df = t.to_pandas()
    rvs_df["source_id"] = rvs_df["datalinkID"]
    return rvs_df[["source_id", "flux", "flux_error"]]


# ---------------------------------------------------------------------------
# 4. Separate giants and dwarfs, impute missing labels
# ---------------------------------------------------------------------------
def impute_missing_labels(df, impute_cols, err_flag=9999):
    df = df.copy()
    for p in impute_cols:
        err_col = f"e_{p}"
        mask = (
            df[p].isna()
            | df[p].astype(str).isin(["--", "masked", "<Masked>"])
            | df[err_col].isna()
            | df[err_col].astype(str).isin(["--", "masked", "<Masked>"])
        )
        med = np.median(df.loc[~mask, p])
        df.loc[mask, p] = med
        df.loc[mask, err_col] = err_flag
    return df


def build_giants(training_set):
    giants = training_set[(training_set["logg"] > 1.5) & (training_set["logg"] < 3.5)]
    giants = giants[giants["teff"] < 6500]
    #giants = giants[giants["e_fe_h"] < 0.1]
    #giants = giants[giants["e_mg_h"] < 0.1]
    #giants = giants[giants["e_si_h"] < 0.1]
    #giants = giants[giants["e_ni_h"] < 0.1]
    #giants = giants[giants["e_ca_h"] < 0.1]
    #giants = giants[giants["e_ce_h"] < 0.1]
    print(f"number of giants left in the training set = {len(giants)}")
    return impute_missing_labels(giants, GIANT_IMPUTE_COLS)


def build_dwarfs(training_set):
    dwarfs = training_set[training_set["logg"] > 3.5]
    dwarfs = dwarfs[(dwarfs["teff"] < 6500) & (dwarfs["teff"] > 4500)]
    #dwarfs = dwarfs[dwarfs["e_fe_h"] < 0.1]
    #dwarfs = dwarfs[dwarfs["e_mg_h"] < 0.1]
    #dwarfs = dwarfs[dwarfs["e_si_h"] < 0.1]
    #dwarfs = dwarfs[dwarfs["e_ni_h"] < 0.1]
    #dwarfs = dwarfs[dwarfs["e_ca_h"] < 0.1]
    print(f"number of dwarfs left in the training set = {len(dwarfs)}")
    return impute_missing_labels(dwarfs, DWARF_IMPUTE_COLS)


def main():
    df_sdss5 = load_sdss_catalog()
    gaia_df = load_gaia_ids_and_colors()
    training_set = cross_match(gaia_df, df_sdss5)

    rvs_df = load_training_rvs()
    training_set = training_set.merge(rvs_df, on="source_id", how="inner")
    print(f"number of stars with matched RVS spectra = {len(training_set)}")

    giants = build_giants(training_set)
    dwarfs = build_dwarfs(training_set)

    giants.to_pickle(OUT_GIANTS)
    dwarfs.to_pickle(OUT_DWARFS)
    print(f"wrote {len(giants)} giants -> {OUT_GIANTS}")
    print(f"wrote {len(dwarfs)} dwarfs -> {OUT_DWARFS}")


if __name__ == "__main__":
    main()
