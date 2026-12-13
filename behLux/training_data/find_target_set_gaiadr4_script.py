import sys

import numpy as np
import pandas as pd
import h5py

sys.path.append('..')
from plot_style import set_style

set_style()

# # Find target data (Gaia DR4 RVS spectra, no labels)
#
# find_target_data_DR4.ipynb already did the CMD/KDTree match against the
# ASPCAP-trained giants/dwarfs training sets and saved the matched target
# IDs + colors:
#   target_gaiadr4_giants_colors_and_ids.parquet
#   target_gaiadr4_dwarfs_colors_and_ids.parquet
#
# Here we only need the source_id column from those -- the target set has no
# labels, so there's nothing to merge in beyond RVS flux/flux_error. Same
# Gaia DR4 RVS file and chunked-read pattern as
# find_training_set_gaiadr4_luminaire_script.py.

giants_ids_file = "../../data/target_gaiadr4_giants_colors_and_ids.parquet"
dwarfs_ids_file = "../../data/target_gaiadr4_dwarfs_colors_and_ids.parquet"

target_giants_ids = pd.read_parquet(giants_ids_file, columns=["source_id"])
target_dwarfs_ids = pd.read_parquet(dwarfs_ids_file, columns=["source_id"])

target_giants_ids["source_id"] = target_giants_ids["source_id"].astype(np.int64)
target_dwarfs_ids["source_id"] = target_dwarfs_ids["source_id"].astype(np.int64)

print("number of target giant IDs = ", len(target_giants_ids))
print("number of target dwarf IDs = ", len(target_dwarfs_ids))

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


giants_rows = find_rows_in_gaia(target_giants_ids['source_id'].values)
giants_rows = giants_rows[gaia_snr[giants_rows] > 100]

dwarfs_rows = find_rows_in_gaia(target_dwarfs_ids['source_id'].values)
dwarfs_rows = dwarfs_rows[gaia_snr[dwarfs_rows] > 100]

print("number of target giants with dr4 snr > 100 = ", len(giants_rows))
print("number of target dwarfs with dr4 snr > 100 = ", len(dwarfs_rows))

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

target_rvs_df = pd.DataFrame({
    'source_id': gaia_ids[all_rows].astype(np.int64),
    'flux': list(flux_selected),
    'flux_error': list(flux_error_selected),
})

n_empty = np.sum(np.all(flux_selected == 0, axis=1))
print("spectra that are all zeros = ", n_empty, "out of", len(flux_selected))

# No labels to merge in -- just attach flux/flux_error to each ID list.
target_giants = target_giants_ids.merge(target_rvs_df, on='source_id', how='inner')
target_dwarfs = target_dwarfs_ids.merge(target_rvs_df, on='source_id', how='inner')

print("number of target giants with matched spectra = ", len(target_giants))
print("number of target dwarfs with matched spectra = ", len(target_dwarfs))

# Large files (flux/flux_error are 961-element arrays per star) -- Parquet,
# same format already used for the matched target IDs above.
target_giants.to_parquet('../../data/target_giants_GaiaDR4_matched_with_ASPCAP.parquet', index=False)
target_dwarfs.to_parquet('../../data/target_dwarfs_GaiaDR4_matched_with_ASPCAP.parquet', index=False)
