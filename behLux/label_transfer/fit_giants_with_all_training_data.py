import sys

import jax
import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.distributions.constraints import real
import pandas as pd

import pollux as plx
from pollux.models.transforms import LinearTransform

from process_rvs import process_spectra

jax.config.update("jax_enable_x64", True)

sys.path.append('..')
from plot_style import set_style

set_style()


df_stars = pd.read_pickle('../../data/training_set_giants.pkl')
df_gaia_rvs = pd.read_pickle('../../data/test_set_KDTree_giants_rvs_fluxes.pkl')

# Make sure no training star falls in target set
df_gaia_rvs = df_gaia_rvs[~df_gaia_rvs['source_id'].isin(df_stars['source_id'])].reset_index(drop=True)

n_all_stars = len(df_stars)
#n_stars = 500  # number of simulated stars to generate in the train and test sets
n_stars = n_all_stars
labels = ['teff', 'logg', 'fe_h', 'mg_h', 'n_h', 'si_h', 'ni_h', 'ca_h', 'ce_h', 'm_h_atm', 'alpha_m_atm']
n_labels = len(labels)  # number of labels to generate per star
#n_latents = n_labels * 4  # size of the latent vector per star
n_latents = 21
n_flux = 2401  # number of spectral flux pixels per star

rng = np.random.default_rng(seed=8675309)

A = np.zeros((n_labels, n_latents))
A[0, 0] = 1.0
A[1, 1] = 1.0

B = rng.normal(scale=0.1, size=(n_flux, n_latents))
B[:, 0] = B[:, 0] + 4 * np.exp(-0.5 * (np.arange(n_flux) - n_flux / 2) ** 2 / 5**2)
B[:, 1] = B[:, 1] + 2 * np.exp(-0.5 * (np.arange(n_flux) - n_flux / 4) ** 2 / 3**2)


#df_stars = df_stars[:n_stars]
#df_gaia_rvs = df_gaia_rvs[:500]
print("len training set stars = ", len(df_stars))
print("len all stars = ", len(df_gaia_rvs))

# List of error column names corresponding to labels
params_errors = [f"e_{p}" if not p.startswith('e_') else p for p in labels]

# Stack columns for labels
df_stars_labels = np.column_stack([df_stars[p] for p in labels])

# Stack columns for errors
df_stars_label_errs = np.column_stack([df_stars[e] for e in params_errors])

df_stars = df_stars.reset_index(drop=True)


# Apply Ca mask

fluxes_with_ca_mask = []
flux_errs_with_ca_mask = []

lambdas = np.linspace(846, 870, 2401)

for i in range(len(df_stars['flux'])):
	flux_single,flux_err_single = process_spectra(lambdas,df_stars['flux'].iloc[i],df_stars['flux_error'].iloc[i])

	fluxes_with_ca_mask.append(flux_single)
	flux_errs_with_ca_mask.append(flux_err_single)

stars_dict = {
    'label': df_stars_labels,
    'label_err': df_stars_label_errs,
    'flux': fluxes_with_ca_mask,
    'flux_err': flux_errs_with_ca_mask
}


stars_dict['flux'] = np.vstack([f.filled(1) if isinstance(f, np.ma.MaskedArray) else f
                              for f in stars_dict['flux']])

# Convert flux_err list to 2D array
stars_dict['flux_err'] = np.vstack([f.filled(9999) if isinstance(f, np.ma.MaskedArray) else f
                                  for f in stars_dict['flux_err']])


all_data = plx.data.PolluxData(
    flux=plx.data.OutputData(
        stars_dict["flux"],
        err=stars_dict["flux_err"],
        preprocessor=plx.data.ShiftScalePreprocessor.from_data(stars_dict["flux"]),
    ),
    label=plx.data.OutputData(
        stars_dict["label"],
        err=stars_dict["label_err"],
        preprocessor=plx.data.ShiftScalePreprocessor.from_data(stars_dict["label"]),
    )
)

preprocessed_data = all_data.preprocess()

train_data = preprocessed_data

model = plx.LuxModel(latent_size=n_latents)

model.register_output("label", LinearTransform(output_size=n_labels))
model.register_output("flux", LinearTransform(output_size=n_flux))

opt_pars, svi_results = model.optimize(
    train_data,
    rng_key=jax.random.PRNGKey(112358),
    optimizer=numpyro.optim.Adam(1e-3),
    num_steps=10_000,
    svi_run_kwargs={"progress_bar": False},
)

svi_results.losses.block_until_ready()

plt.plot(svi_results.losses[-1000000:])
plt.savefig("loss_plot.pdf", dpi=300, bbox_inches="tight")
plt.close()

predict_train_values = model.predict_outputs(opt_pars["latents"], opt_pars)


fixed_pars = {
    "label": {"data": {"A": opt_pars["label"]["data"]["A"]}},
    "flux": {"data": {"A": opt_pars["flux"]["data"]["A"]}},
}


pt_style = {"ls": "none", "ms": 2.0, "alpha": 0.5, "marker": "o", "color": "k"}

fig, axes = plt.subplots(3, 4, figsize=(12, 10), layout="constrained")
axes = axes.flatten()

for i in range(predict_train_values["label"].shape[1]):
    axes[i].plot(
        predict_train_values["label"][:, i], train_data["label"].data[:, i], **pt_style
    )
    axes[i].set(xlabel=f"Predicted label {i} ({labels[i]})", ylabel=f"True label {i}")
    axes[i].axline([0, 0], slope=1, color="tab:green", zorder=-100)

for j in range(len(labels), len(axes)):
    axes[j].axis("off")

_ = fig.suptitle("Training set: predicted vs. true labels", fontsize=22)
plt.savefig("train_labels.pdf", dpi=300, bbox_inches="tight")
plt.close(fig)

# processing for all gaia rvs
all_fluxes_with_ca_mask = []
all_flux_errs_with_ca_mask = []


for i in range(len(df_gaia_rvs['flux'])):
	all_flux_single,all_flux_err_single = process_spectra(lambdas,df_gaia_rvs['flux'].iloc[i],df_gaia_rvs['flux_error'].iloc[i])

	all_fluxes_with_ca_mask.append(all_flux_single)
	all_flux_errs_with_ca_mask.append(all_flux_err_single)
	

all_flux_dict = {
    'flux': all_fluxes_with_ca_mask,
    'flux_err': all_flux_errs_with_ca_mask
}


all_flux_dict['flux'] = np.vstack([f.filled(1) if isinstance(f, np.ma.MaskedArray) else f
                              for f in all_flux_dict['flux']])

# Convert flux_err list to 2D array
all_flux_dict['flux_err'] = np.vstack([f.filled(9999) if isinstance(f, np.ma.MaskedArray) else f
                                  for f in all_flux_dict['flux_err']])

all_flux_data = plx.data.PolluxData(
    flux=plx.data.OutputData(
        all_flux_dict["flux"],
        err=all_flux_dict["flux_err"],
        # Reuse the exact preprocessor from your training set
        preprocessor=all_data["flux"].preprocessor, 
    )
)

preprocessed_all_flux_data = all_flux_data.preprocess()

# FIX: Use preprocessed_all_flux_data, not all_flux_data
flux_only_data = plx.data.PolluxData(flux=preprocessed_all_flux_data["flux"])

opt_pars_all_data, _ = model.optimize(
    flux_only_data,
    rng_key=jax.random.PRNGKey(12345),
    optimizer=numpyro.optim.Adam(1e-3),
    num_steps=10_000,
    fixed_pars=fixed_pars,
    names=["flux"],
    svi_run_kwargs={"progress_bar": False},
)

predict_all_values_flux = model.predict_outputs(
    opt_pars_all_data["latents"], opt_pars
)

predict_all_unprocessed_flux = all_data.unprocess(predict_all_values_flux)

pred_data = predict_all_unprocessed_flux["label"].data[:]

data_to_save = pred_data[:, :len(labels)]

df_output = pd.DataFrame(data_to_save, columns=labels)

df_output['source_id'] = df_gaia_rvs['source_id']

df_output.to_csv("../../data/giants_predicted_trained_on_all_data.csv", index=False)

df_output['fe_mg'] = df_output['fe_h'] - df_output['mg_h']
 
plt.figure()
plt.scatter(df_output['mg_h'], df_output['fe_mg'], s=5)

# If you don't have labeled artists, plt.legend() will throw a warning, 
# so you may want to remove it or add a label to the scatter plot.
plt.legend() 

plt.ylim(-0.8, 0.5)
plt.xlim(-0.8, 0.6)
plt.xlabel('[Mg/H]')
plt.ylabel('[Fe/Mg]')
plt.savefig("plots/target_set/fe_mg_scatter_giants.pdf", dpi=300, bbox_inches="tight")
plt.close()