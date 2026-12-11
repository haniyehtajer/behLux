import sys

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import pickle
import h5py

from matplotlib.pyplot import figure
from astropy.io import fits
from astropy.table import Table

from astropy.coordinates import SkyCoord
from astropy import units as u
from astropy.table import QTable

sys.path.append('..')
from plot_style import set_style

set_style()
plt.rcParams['text.usetex'] = False

# # 1. Find training data
#
# Here, we will:
#
# 1. Import SDSS data (Luminaire catalog), apply some filters
#
# 2. Separate giants and dwarfs
#
# 3. Save training set IDs to look up their RVS spectra in Gaia DR4

# ## Import SDSS data
#
# Cuts on SDSS:
#
# SNR > 50 (before it used to be 200)
#
# (no errors on mg_h or fe_h applied anymore)
#
# We will apply temperature cuts later on, where we separate giants and dwarfs.

filename = "../../data/luminaire-RC9-20261202.parquet"

label_cols = ['teff', 'logg', 'm_h', 'alpha_m']

keep_cols = ['snr', 'gaia_dr3_source']

for p in label_cols:
    keep_cols.append(p)
    keep_cols.append(f"{p}_err")

df_luminaire = pd.read_parquet(filename, columns=keep_cols)

print("columns kept = ", list(df_luminaire.columns))

df_luminaire = df_luminaire[df_luminaire['snr'] >= 50]

# Stars without a Gaia DR3 match have gaia_dr3_source <= 0
df_luminaire = df_luminaire[df_luminaire['gaia_dr3_source'] > 0]

# Keep only the highest-SNR entry for each Gaia star
df_luminaire = df_luminaire.sort_values(['snr'], ascending=False)
df_luminaire = df_luminaire.drop_duplicates(subset='gaia_dr3_source', keep='first')

print("number of stars in SDSS = ", len(df_luminaire))

df_luminaire['source_id'] = df_luminaire['gaia_dr3_source'].astype(np.int64)

print("number of stars without a gaia id = ", df_luminaire['source_id'].isna().sum())
print("number of unique gaia ids = ", df_luminaire['source_id'].nunique())

# Next, we need to divide the training set into dwarfs and giants, and choose labels for each.

# Make cuts to find giants, and save everything clean and ready to use for Lux.
#
# 1. Select logg between 1.5 and 3.5
#
# 2. Select teff < 6500 (get rid of very hot ones) but no temperature cut needed for cool stars
#
# 3. Select ones with low errors on metallicities in all elements used for giants

giants_label_names = ['source_id', 'teff', 'teff_err', 'logg', 'logg_err', 'm_h', 'm_h_err', 'alpha_m', 'alpha_m_err']

training_giants = df_luminaire[(df_luminaire['logg'] > 1.5) & (df_luminaire['logg'] < 3.5)]
training_giants = training_giants[training_giants['teff'] < 6500]
training_giants = training_giants.copy()

print("number of giants left in the training set = ", len(training_giants))

# Make it ready to use for Lux.

print(list(training_giants.columns))

# Now the same thing for dwarfs:
#
# 1. Select logg > 3.5
#
# 2. Select teff < 6500 (get rid of very hot ones) and also get rid of cool ones (teff > 4500)
#
# 3. Select ones with low errors on metallicities in all elements used for dwarfs

dwarfs_label_names = ['source_id', 'teff', 'teff_err', 'logg', 'logg_err', 'm_h', 'm_h_err', 'alpha_m', 'alpha_m_err']

training_dwarfs = df_luminaire[df_luminaire['logg'] > 3.5]
training_dwarfs = training_dwarfs[(training_dwarfs['teff'] < 6500) & (training_dwarfs['teff'] > 4500)]
training_dwarfs = training_dwarfs.copy()

print("number of dwarfs left in the training set = ", len(training_dwarfs))

# Save training set IDs to look up their RVS spectra in Gaia DR4.

training_giants.to_csv("../../data/training_set_giants_sdss_only_IDs_luminaire_rc9.csv", index=False)
training_dwarfs.to_csv("../../data/training_set_dwarfs_sdss_only_IDs_luminaire_rc9.csv", index=False)

# # Working with DR4 Spectra

filename_path_dr4 = '../../data/gaiadr4/rvs_mean_spectrum_sn_gt_20.h5'
f = h5py.File(filename_path_dr4, 'r')

gaia_ids = f['source_id'][:]
gaia_snr = f['rvs_spec_sig_to_noise'][:]

# Wavelengths for the spectra
lambdas = f['wavelength'][:]

# np.searchsorted only works on a sorted array, so we search in a sorted
# copy of the Gaia IDs and then map back to the original row numbers.
gaia_sort_order = np.argsort(gaia_ids)
gaia_ids_sorted = gaia_ids[gaia_sort_order]


def find_rows_in_gaia(source_ids):
    """Return the row numbers in the DR4 file for the source_ids that exist there."""
    in_gaia = np.isin(source_ids, gaia_ids)
    ids_found = source_ids[in_gaia]

    positions_in_sorted = np.searchsorted(gaia_ids_sorted, ids_found)
    rows = gaia_sort_order[positions_in_sorted]

    return rows


giants_rows = find_rows_in_gaia(training_giants['source_id'].values)
giants_rows = giants_rows[gaia_snr[giants_rows] > 100]

dwarfs_rows = find_rows_in_gaia(training_dwarfs['source_id'].values)
dwarfs_rows = dwarfs_rows[gaia_snr[dwarfs_rows] > 100]

print("number of giants with dr4 snr > 100 = ", len(giants_rows))
print("number of dwarfs with dr4 snr > 100 = ", len(dwarfs_rows))

# np.union1d returns the rows sorted, which the chunked reading below relies on
all_rows = np.union1d(giants_rows, dwarfs_rows)

n_rows_total = len(gaia_ids)
n_wave = len(lambdas)

flux_selected = np.zeros((len(all_rows), n_wave), dtype=np.float32)
flux_error_selected = np.zeros((len(all_rows), n_wave), dtype=np.float32)

chunk_size = 100000

for start in range(0, n_rows_total, chunk_size):
    end = min(start + chunk_size, n_rows_total)
    in_chunk = (all_rows >= start) & (all_rows < end)
    if not np.any(in_chunk):
        continue

    flux_chunk = f['flux'][start:end]
    flux_error_chunk = f['flux_error'][start:end]

    rows_in_chunk = all_rows[in_chunk] - start
    flux_selected[in_chunk] = flux_chunk[rows_in_chunk]
    flux_error_selected[in_chunk] = flux_error_chunk[rows_in_chunk]

    print("read rows up to", end, "of", n_rows_total)

f.close()

training_rvs_df = pd.DataFrame({
    'source_id': gaia_ids[all_rows].astype(np.int64),
    'rvs_spec_sig_to_noise': gaia_snr[all_rows],
    'flux': list(flux_selected),
    'flux_error': list(flux_error_selected),
})

training_rvs_df.head()

eg_star = training_rvs_df.iloc[0]

plt.plot(lambdas, eg_star['flux'])
plt.xlabel('Wavelength [nm]', fontsize=20)
plt.ylabel('Flux', fontsize=20)

training_giants = training_giants.merge(training_rvs_df, on='source_id', how='inner')
training_dwarfs = training_dwarfs.merge(training_rvs_df, on='source_id', how='inner')

print("number of giants in the training set = ", len(training_giants))
print("number of dwarfs in the training set = ", len(training_dwarfs))

for p in label_cols:
    err_col = f"{p}_err"
    # Boolean mask of missing values (NaN)
    mask = training_giants[p].isna() | training_giants[p].astype(str).isin(['--', 'masked', '<Masked>']) | training_giants[err_col].isna() | training_giants[err_col].astype(str).isin(['--', 'masked', '<Masked>'])
    stars_masked = training_giants[~mask]
    med = np.median(stars_masked[p])
    training_giants.loc[mask, p] = med
    training_giants.loc[mask, err_col] = 1e9

training_giants.to_pickle('../../data/training_set_gaiadr4_giants_luminaire_rc9_and_spectra.pkl')

for p in label_cols:
    err_col = f"{p}_err"
    # Boolean mask of missing values (NaN)
    mask = training_dwarfs[p].isna() | training_dwarfs[p].astype(str).isin(['--', 'masked', '<Masked>']) | training_dwarfs[err_col].isna() | training_dwarfs[err_col].astype(str).isin(['--', 'masked', '<Masked>'])
    stars_masked = training_dwarfs[~mask]
    med = np.median(stars_masked[p])
    training_dwarfs.loc[mask, p] = med
    training_dwarfs.loc[mask, err_col] = 1e9

training_dwarfs.to_pickle('../../data/training_set_gaiadr4_dwarfs_luminaire_rc9_and_spectra.pkl')


n_empty = np.sum(np.all(flux_selected == 0, axis=1))
print("spectra that are all zeros = ", n_empty, "out of", len(flux_selected))