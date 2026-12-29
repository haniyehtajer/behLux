"""Predict labels for the (unlabeled) target set using the model fit by
fit_gencannon16_nocolor_noreweight_gaiadr4.py.

Loads that script's saved `fitted_model_{STAR_TYPE}.pkl` (optimized flux
params + preprocessors), holds the flux params fixed, and optimizes ONLY the
latents for the target-set spectra -- the same "flux only" inference the fit
script uses for its held-out test set (stage 2), just applied to the full,
unlabeled target sample instead.

Usage:
    python predict_gencannon16_nocolor_noreweight_gaiadr4.py

Outputs (written to ./outputs_gaiadr4/, next to this script):
    target_predictions_{STAR_TYPE}.csv      per-star predicted labels
"""

import pathlib
import pickle

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd

import pollux as plx

from behLux.genCannon.GaiaDR4.giants_training_set_experiments_scripts.fit_gencannon16_nocolor_noreweight_gaiadr4 import LR, NUM_STEPS, OUT_DIR, build_gencannon

# ---------------------------------------------------------------------------
# Config -- must match the fitted model being loaded.
# ---------------------------------------------------------------------------
STAR_TYPE = "giants"  # "giants" or "dwarfs"
SEED_PREDICT = 54321

DATA_DIR = pathlib.Path("/home/tajer.1/behLux/data")
fitted_model_file = OUT_DIR / f"fitted_model_{STAR_TYPE}.pkl"


def load_target_arrays(star_type, data_dir=DATA_DIR):
    """Load the (unlabeled) target-set RVS spectra for giants/dwarfs.

    Same masked-array handling as the fit script's `load_rvs_arrays`, minus
    the label loading -- the target set has no ASPCAP labels.
    """
    tg = pd.read_pickle(data_dir / f"target_set_gaiadr4_{star_type}_rvs_fluxes.pkl")

    def stack_ma(col, fill):
        ma = np.ma.stack([np.ma.asarray(x, dtype="f8") for x in tg[col].values])
        return np.asarray(np.ma.filled(ma, fill), dtype="f8")

    fluxes = stack_ma("flux", 1.0)
    fluxes_err = stack_ma("flux_error", 1e3)
    bad = ~np.isfinite(fluxes)
    fluxes[bad] = 1.0
    fluxes_err[~np.isfinite(fluxes_err) | (fluxes_err <= 0) | bad] = 1e3

    return {
        "source_id": tg["source_id"].to_numpy(),
        "fluxes": fluxes,
        "fluxes_err": fluxes_err,
    }


def main():
    print(f"=== GenCannon predict: latent_size=16, nocolor, noreweight -- {STAR_TYPE} ===")

    with open(fitted_model_file, "rb") as f:
        fitted = pickle.load(f)
    assert fitted["star_type"] == STAR_TYPE, (
        f"fitted model at {fitted_model_file} is for star_type="
        f"'{fitted['star_type']}', not '{STAR_TYPE}'"
    )
    latent_size = fitted["latent_size"]
    n_flux = fitted["n_flux"]
    n_lab = fitted["n_lab"]
    label_names = fitted["label_names"]
    opt_params = fitted["opt_params"]
    flux_preprocessor = fitted["flux_preprocessor"]
    label_preprocessor = fitted["label_preprocessor"]

    arrays = load_target_arrays(STAR_TYPE)
    print(f"[{STAR_TYPE}] target stars: {len(arrays['source_id'])}")
    assert arrays["fluxes"].shape[1] == n_flux, (
        f"target spectra have {arrays['fluxes'].shape[1]} pixels, "
        f"but the fitted model expects {n_flux}"
    )

    # Reuse the training run's fitted flux preprocessor to standardize the
    # target fluxes the same way the training/test fluxes were standardized.
    target_data = plx.data.PolluxData(
        flux=plx.data.OutputData(
            arrays["fluxes"],
            err=arrays["fluxes_err"],
            preprocessor=flux_preprocessor,
        ),
    ).preprocess()

    # Same latent prior as training: leading n_lab latents (the labels) stay
    # unit-variance, the extra "systematics" latents are shrunk ~1/sqrt(k).
    _sig = np.full(latent_size, 1.0 / np.sqrt(latent_size))
    _sig[:n_lab] = 1.0
    latents_prior = dist.Normal(jnp.zeros(latent_size), jnp.asarray(_sig))

    model = build_gencannon(latent_size, n_flux, n_lab)

    # Hold the fitted flux params fixed; only the latents are free to vary.
    fixed_pars = {"flux": {}}
    if "data" in opt_params["flux"]:
        fixed_pars["flux"]["data"] = opt_params["flux"]["data"]
    if opt_params["flux"].get("err"):
        fixed_pars["flux"]["err"] = opt_params["flux"]["err"]

    print("fitting target-set latents (flux only)...")
    target_opt, target_svi = model.optimize(
        target_data,
        rng_key=jax.random.PRNGKey(SEED_PREDICT),
        num_steps=NUM_STEPS,
        optimizer=numpyro.optim.Adam(LR),
        latents_prior=latents_prior,
        fixed_pars=fixed_pars,
        names=["flux"],
        svi_run_kwargs={"progress_bar": True},
    )
    target_svi.losses.block_until_ready()

    # GenCannon's label output is a paramless identity slice -- labels ARE
    # the leading latents, unstandardized with the saved label preprocessor.
    pred = (
        np.asarray(target_opt["latents"])[:, :n_lab]
        * np.asarray(label_preprocessor.scale)
        + np.asarray(label_preprocessor.loc)
    )

    out = {"source_id": arrays["source_id"]}
    for i, name in enumerate(label_names):
        out[name] = pred[:, i]
    out_df = pd.DataFrame(out)

    out_path = OUT_DIR / f"target_predictions_{STAR_TYPE}.csv"
    out_df.to_csv(out_path, index=False)
    print(f"done. predictions written to {out_path}")


if __name__ == "__main__":
    main()
