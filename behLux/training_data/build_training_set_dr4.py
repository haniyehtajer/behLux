"""Build the training set (section 1 of find_training_and_test_data_ready_for_gaia_dr4.ipynb)
as a standalone script.

Differs from the notebook in how the Gaia side is obtained: instead of reading a
pre-downloaded `gaia_IDs_and_colors.csv` and later hand-uploading a VOTable of
source_ids to Gaia AIP for RVS spectra, this script queries local Gaia DR4
Parquet files directly with DuckDB -- for both `gaia_source` and the RVS mean
spectra -- following the pattern in `duckb_example/query.py` and
`duckb_example/cool_giants_rv.ipynb`. No manual archive round trip.

ASSUMPTIONS (flagged, not verified against an actual DR4 schema):
  - `teff_gspphot` / `logg_gspphot` -> `teff` / `logg` in DR4 gaia_source, per the
    comment in duckb_example/cool_giants_rv.sql. `mh_gspphot` -> `mh` is assumed
    by the same convention; this one is NOT confirmed anywhere in this repo.
  - DR4 gaia_source has no `has_rvs` boolean (at least none used in the duckdb
    example); `rvs_spec_sig_to_noise IS NOT NULL` is used instead, which is the
    same condition in practice (that column is only populated when has_rvs).
  - RVS mean spectra are assumed to live as local Parquet too, with the same
    columns as the DR3 VOTable this notebook used to read: `source_id`, `flux`,
    `flux_error`. Point RVS_PARQUET_GLOB at wherever that lives.

Output columns are intentionally narrower than the existing
`training_set_{giants,dwarfs}.pkl` (which carry the full per-element abundance
list for the Lux label_transfer scripts): just source_id, teff, logg, m_h_atm,
alpha_m_atm, their errors, and the RVS flux/flux_error arrays. That's why this
writes to `*_dr4.pkl` filenames -- so it doesn't silently overwrite the inputs
`fit_giants_script.py` / `fit_dwarfs_script.py` / GenCannon's fit script expect.
Rename the OUT_* paths below if you actually want to replace those.
"""

import pathlib

import duckdb
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.table import QTable, Table

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATA_DIR = pathlib.Path(__file__).resolve().parents[2] / "data"

ASPCAP_FITS = DATA_DIR / "astraAllStarASPCAP-1.0.0.fits"
SDSS_SNR_MIN = 50  # per the DR4 notebook; was 200 in the DR3 version

# Point these at your local Gaia DR4 Parquet mirrors.
GAIA_SOURCE_PARQUET_GLOB = "/data/gaia_dr4/gaia_source/*.parquet"
RVS_PARQUET_GLOB = "/data/gaia_dr4/rvs_mean_spectrum/*.parquet"
GAIA_RVS_SNR_MIN = 100

OUT_GIANTS = DATA_DIR / "training_set_giants_dr4.pkl"
OUT_DWARFS = DATA_DIR / "training_set_dwarfs_dr4.pkl"

LABEL_COLS = ["teff", "logg", "m_h_atm", "alpha_m_atm"]
OUTPUT_COLS = (
    ["source_id"]
    + [c for p in LABEL_COLS for c in (p, f"e_{p}")]
    + ["flux", "flux_error"]
)


# ---------------------------------------------------------------------------
# 1. SDSS-V ASPCAP catalog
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
    df = df.sort_values("snr", ascending=False)
    df = df.drop_duplicates(subset="gaia_dr3_source_id", keep="first")
    print(f"SDSS-V stars after cuts (snr>={snr_min}): {len(df)}")
    return df


# ---------------------------------------------------------------------------
# 2. Gaia DR4 gaia_source, via DuckDB over local Parquet
#    (translated from the DR3 ADQL query documented in the notebook)
# ---------------------------------------------------------------------------
def query_gaia_source(con, parquet_glob=GAIA_SOURCE_PARQUET_GLOB, rvs_snr_min=GAIA_RVS_SNR_MIN):
    path_sql = parquet_glob.replace("'", "''")
    con.execute(
        f"""
        CREATE OR REPLACE VIEW gaia_source AS
        SELECT * FROM read_parquet('{path_sql}', union_by_name = true, hive_partitioning = true)
        """
    )

    needed = {
        "source_id", "ra", "dec", "parallax", "pmra", "pmdec", "radial_velocity",
        "rvs_spec_sig_to_noise", "teff", "logg", "mh", "phot_g_mean_mag", "phot_rp_mean_mag",
    }
    available = {r[0] for r in con.execute("DESCRIBE gaia_source").fetchall()}
    missing = needed - available
    assert not missing, f"columns not in the Gaia DR4 Parquet files: {sorted(missing)}"

    gaia_df = con.sql(
        f"""
        SELECT
            CAST(source_id AS BIGINT) AS source_id,
            ra, dec, parallax, pmra, pmdec, radial_velocity, rvs_spec_sig_to_noise,
            teff, logg, mh, phot_g_mean_mag, phot_rp_mean_mag
        FROM gaia_source
        WHERE rvs_spec_sig_to_noise IS NOT NULL
          AND rvs_spec_sig_to_noise > {rvs_snr_min}
        """
    ).df()
    print(f"Gaia DR4 sources with RVS, SNR>{rvs_snr_min}: {len(gaia_df)}")
    return gaia_df


# ---------------------------------------------------------------------------
# 3. RVS mean spectra for the cross-matched stars, also via DuckDB/Parquet
# ---------------------------------------------------------------------------
def query_rvs_spectra(con, source_ids, parquet_glob=RVS_PARQUET_GLOB):
    path_sql = parquet_glob.replace("'", "''")
    con.execute(
        f"""
        CREATE OR REPLACE VIEW rvs_mean_spectrum AS
        SELECT * FROM read_parquet('{path_sql}', union_by_name = true, hive_partitioning = true)
        """
    )

    available = {r[0] for r in con.execute("DESCRIBE rvs_mean_spectrum").fetchall()}
    missing = {"source_id", "flux", "flux_error"} - available
    assert not missing, f"columns not in the RVS Parquet files: {sorted(missing)}"

    con.register("training_ids", pd.DataFrame({"source_id": np.asarray(source_ids, dtype="int64")}))
    rvs_df = con.sql(
        """
        SELECT r.source_id, r.flux, r.flux_error
        FROM rvs_mean_spectrum AS r
        JOIN training_ids AS t ON t.source_id = r.source_id
        """
    ).df()
    print(f"RVS spectra matched for {len(rvs_df)} / {len(source_ids)} training IDs")
    return rvs_df


# ---------------------------------------------------------------------------
# 4. Cross-match, split giants/dwarfs, impute, trim to the requested columns
# ---------------------------------------------------------------------------
def cross_match(gaia_df, df_sdss5):
    training_set = gaia_df.merge(
        df_sdss5, left_on="source_id", right_on="gaia_dr3_source_id", how="inner"
    )
    print(f"stars in both Gaia and SDSS-V: {len(training_set)}")
    return training_set


def split_giants_dwarfs(training_set):
    giants = training_set[(training_set["logg"] > 1.5) & (training_set["logg"] < 3.5)]
    giants = giants[giants["teff"] < 6500]

    dwarfs = training_set[training_set["logg"] > 3.5]
    dwarfs = dwarfs[(dwarfs["teff"] < 6500) & (dwarfs["teff"] > 4500)]

    print(f"giants after logg/teff cuts: {len(giants)}")
    print(f"dwarfs after logg/teff cuts: {len(dwarfs)}")
    return giants.copy(), dwarfs.copy()


def impute_missing_labels(df, label_cols=LABEL_COLS, err_flag=1e9):
    df = df.copy()
    for p in label_cols:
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


def main():
    con = duckdb.connect()

    df_sdss5 = load_sdss_catalog()
    gaia_df = query_gaia_source(con)
    training_set = cross_match(gaia_df, df_sdss5)

    rvs_df = query_rvs_spectra(con, training_set["source_id"].unique())
    training_set = training_set.merge(rvs_df, on="source_id", how="inner")
    print(f"stars with matched RVS spectra: {len(training_set)}")

    giants, dwarfs = split_giants_dwarfs(training_set)
    giants = impute_missing_labels(giants)
    dwarfs = impute_missing_labels(dwarfs)

    giants[OUTPUT_COLS].to_pickle(OUT_GIANTS)
    dwarfs[OUTPUT_COLS].to_pickle(OUT_DWARFS)
    print(f"wrote {len(giants)} giants -> {OUT_GIANTS}")
    print(f"wrote {len(dwarfs)} dwarfs -> {OUT_DWARFS}")


if __name__ == "__main__":
    main()
