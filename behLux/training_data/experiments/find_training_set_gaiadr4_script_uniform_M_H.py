import sys

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import pickle

from matplotlib.pyplot import figure
from astropy.io import fits
from astropy.table import Table

from astropy.coordinates import SkyCoord
from astropy import units as u
from astropy.table import QTable
from astropy.table import Table

sys.path.append('..')
from plot_style import set_style

set_style()
plt.rcParams['text.usetex'] = False

# # 1. Find training data
#
# Here, we will:
#
# 1. Import SDSS data, apply some filters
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

filename_path = '../../data/astraAllStarASPCAP-1.0.0.fits'

label_cols = ['teff', 'logg','m_h_atm', 'alpha_m_atm']

keep_cols = ['snr', 'gaia_dr3_source_id']
keep_cols += [
    col
    for p in label_cols
    for col in (p, f"e_{p}")
]

# this function is Lucy's way to get rid of columns that are more than 1D (pandas doesn't support that)
def Table_to_pandas(fn):
    data = fits.open(fn, memmap=True)
    hdu_data = data[2].data
    cols = []
    cols_drop = []
    for i in hdu_data.columns.names:
        if i not in keep_cols:
            continue
        if hdu_data.dtype[i].shape == ():
            cols.append(i)
        else:
            cols_drop.append(i)
    print(cols_drop)
    df = QTable([hdu_data[i] for i in cols], names=cols)
    return df.to_pandas()

df_sdss5 = Table_to_pandas(filename_path)

print("columns kept = ", list(df_sdss5.columns))
print("columns not found in the file = ", [c for c in keep_cols if c not in df_sdss5.columns])

df_sdss5 = df_sdss5[(df_sdss5['snr']>=50)]

df_sdss5 = df_sdss5[df_sdss5['gaia_dr3_source_id'] > 0]

df_sdss5 = df_sdss5.sort_values(['snr'], ascending=False)
df_sdss5 = df_sdss5.drop_duplicates(subset='gaia_dr3_source_id', keep='first')

print("number of stars in SDSS = ", len(df_sdss5))

df_sdss5['source_id'] = df_sdss5['gaia_dr3_source_id']

print("number of stars without a gaia id = ", df_sdss5['source_id'].isna().sum())
print("number of unique gaia ids = ", df_sdss5['source_id'].nunique())

# Next, we need to divide the training set into dwarfs and giants, and choose labels for each.

# Make cuts to find giants, and save everything clean and ready to use for Lux.
#
# 1. Select logg between 1.5 and 3.5
#
# 2. Select teff < 6500 (get rid of very hot ones) but no temperature cut needed for cool stars 
#
# 3. Select ones with low errors on metallicities in all elements used for giants

giants_label_names = ['source_id', 'teff', 'e_teff', 'logg', 'e_logg', 'm_h_atm', 'e_m_h_atm', 'alpha_m_atm', 'e_alpha_m_atm']

training_giants = df_sdss5[(df_sdss5['logg'] > 1.5) & (df_sdss5['logg'] < 3.5)]
training_giants = training_giants[(training_giants['teff'] < 6500)]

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

dwarfs_label_names = ['source_id', 'teff', 'e_teff', 'logg', 'e_logg', 'm_h_atm', 'e_m_h_atm', 'alpha_m_atm', 'e_alpha_m_atm']

training_dwarfs = df_sdss5[(df_sdss5['logg'] > 3.5)]
training_dwarfs = training_dwarfs[(training_dwarfs['teff'] < 6500) & (training_dwarfs['teff'] > 4500)]

print("number of dwarfs left in the training set = ", len(training_dwarfs))

# Save training set IDs to look up their RVS spectra in Gaia DR4.

training_giants.to_csv("../../data/training_set_giants_sdss_only_IDs_astrav1.csv", index=False)
training_dwarfs.to_csv("../../data/training_set_dwarfs_sdss_only_IDs_astrav1.csv", index=False)

# # Working with DR4 Spectra

import h5py

filename_path_dr4 = '../../data/gaiadr4/rvs_mean_spectrum_sn_gt_20.h5'
f = h5py.File(filename_path_dr4, 'r')

gaia_ids = f['source_id'][:]
gaia_snr = f['rvs_spec_sig_to_noise'][:]

# Wavelengths for the spectra
lambdas = f['wavelength'][:]

training_giants['source_id'] = training_giants['source_id'].astype(np.int64)
training_dwarfs['source_id'] = training_dwarfs['source_id'].astype(np.int64)

giants_in_gaia = np.isin(training_giants['source_id'].values, gaia_ids)
giants_rows = np.searchsorted(gaia_ids, training_giants['source_id'].values[giants_in_gaia])
giants_rows = giants_rows[gaia_snr[giants_rows] > 100]

dwarfs_in_gaia = np.isin(training_dwarfs['source_id'].values, gaia_ids)
dwarfs_rows = np.searchsorted(gaia_ids, training_dwarfs['source_id'].values[dwarfs_in_gaia])
dwarfs_rows = dwarfs_rows[gaia_snr[dwarfs_rows] > 100]

print("number of giants with dr4 snr > 100 = ", len(giants_rows))
print("number of dwarfs with dr4 snr > 100 = ", len(dwarfs_rows))

all_rows = np.union1d(giants_rows, dwarfs_rows)

n_rows_total = len(gaia_ids)
n_wave = len(lambdas)

flux_selected = np.zeros((len(all_rows), n_wave), dtype=np.float32)
flux_error_selected = np.zeros((len(all_rows), n_wave), dtype=np.float32)

chunk_size = 100000

n_test_chunks = 5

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

training_rvs_df = pd.DataFrame({
    'source_id': gaia_ids[all_rows],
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

for p in ['teff', 'logg', 'm_h_atm', 'alpha_m_atm']:
    err_col = f"e_{p}"
    # Boolean mask of missing values (NaN)
    mask = training_giants[p].isna() | training_giants[p].astype(str).isin(['--', 'masked', '<Masked>']) | training_giants[err_col].isna() | training_giants[err_col].astype(str).isin(['--', 'masked', '<Masked>'])
    stars_masked = training_giants[~mask]
    med = np.median(stars_masked[p])
    training_giants.loc[mask, p] = med
    training_giants.loc[mask, err_col] = 1e9

training_giants.to_pickle('../../data/training_set_gaiadr4_giants_sdss_and_spectra.pkl')

for p in ['teff', 'logg', 'm_h_atm', 'alpha_m_atm']:
    err_col = f"e_{p}"
    # Boolean mask of missing values (NaN)
    mask = training_dwarfs[p].isna() | training_dwarfs[p].astype(str).isin(['--', 'masked', '<Masked>']) | training_dwarfs[err_col].isna() | training_dwarfs[err_col].astype(str).isin(['--', 'masked', '<Masked>'])
    stars_masked = training_dwarfs[~mask]
    med = np.median(stars_masked[p])
    training_dwarfs.loc[mask, p] = med
    training_dwarfs.loc[mask, err_col] = 1e9

training_dwarfs.to_pickle('../../data/training_set_gaiadr4_dwarfs_sdss_and_spectra.pkl')

eg_star = training_giants.iloc[1000]

plt.plot(lambdas, eg_star['flux'])
plt.xlabel('Wavelength [nm]', fontsize=20)
plt.ylabel('Flux', fontsize=20)

n_empty = np.sum(np.all(flux_selected == 0, axis=1))
print("spectra that are all zeros = ", n_empty, "out of", len(flux_selected))
