"""Fit ONE model: GenCannon, latent_size=16, no color, no reweighting.

Experiment variant: trained on training_subset_gaiadr4_dwarfs_uniform.pkl
(behLux/training_data/experiments/), not the full gaiadr4 training set.

NOTE: unlike the giants version, this pickle did not exist anywhere in the
repo/notebooks as of writing this script -- the uniform-in-[M/H] resampling
notebook (find_training_set_gaiadr4_notebook_uniform_M_H.ipynb) only ever
saved a giants version. Build a dwarfs equivalent there (or by hand) before
running this.

Standalone, single-config script -- the "GenCannon_16_nocolor_noreweight" run
from Predict-RVS-w-MWM.py, pulled out of the multi-config grid search into its
own flat script (same data loading / preprocessing / model-building logic,
validated against the current `pollux` API).

Usage:
    python fit_gencannon16_nocolor_noreweight.py

Outputs (written to ./outputs/, next to this script):
    loss_{STAR_TYPE}.pdf                    SVI loss curves (train + test)
    predicted_vs_true_{STAR_TYPE}.pdf       predicted vs. true labels (test set)
    metrics_{STAR_TYPE}.csv                 per-label RMSE / MAD / bias
    test_predictions_{STAR_TYPE}.csv        per-star test-set predictions
    fitted_model_{STAR_TYPE}.pkl            opt_params + preprocessors, for reuse
                                             without refitting (e.g. to predict
                                             labels for a new unlabeled dataset)
"""

import pathlib
import pickle
from dataclasses import dataclass

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from astropy.io import fits

import pollux as plx
from pollux.models.transforms import (
    ConcatenateTransform,
    FunctionTransform,
    LinearTransform,
    PolyFeatureTransform,
    TransformSequence,
)

mpl_pt_style = {"ls": "none", "ms": 2.0, "alpha": 0.4, "marker": "o", "color": "k"}

# ---------------------------------------------------------------------------
# Config -- the one model we're fitting. Change STAR_TYPE to "dwarfs" to fit
# the other subset; everything else follows the grid search's exact settings
# for this config so results are directly comparable to the
# "GenCannon_16_nocolor_noreweight" row in Predict-RVS-w-MWM's metrics table.
# ---------------------------------------------------------------------------
STAR_TYPE = "dwarfs"  # "giants" or "dwarfs"
LATENT_SIZE = 16
NUM_STEPS = 5000  # steps_for(16, base=5000) = 5000 * ceil(16/32) = 5000
LR = 4e-3
SEED_TRAIN = 42
SEED_TEST = 12345
SPLIT_SEED = 42

DATA_DIR = pathlib.Path(
    "/home/tajer.1/behLux/data"
)
sdssv_file = DATA_DIR / "astraAllStarASPCAP-1.0.0.fits"

# Experiment: training_subset_gaiadr4_dwarfs_uniform.pkl, built in behLux/training_data/experiments/
EXPERIMENTS_DIR = pathlib.Path("/home/tajer.1/behLux/behLux/training_data/experiments")
TRAINING_SET_FILE = "training_subset_gaiadr4_dwarfs_uniform.pkl"

OUT_DIR = pathlib.Path(__file__).parent / "outputs_gaiadr4_half_half_uniform"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LABELS = {
    "teff": r"$T_{\rm eff}$",
    "logg": r"$\log g$",
    "m_h_atm": "[M/H]",
    "alpha_m_atm": r"[$\alpha$/M]",
}
LABEL_NAMES = list(LABELS.keys())


# ---------------------------------------------------------------------------
# Data loading (same as Predict-RVS-w-MWM.py)
# ---------------------------------------------------------------------------
def load_astra_labels(gaia_ids, astra_file=sdssv_file):
    """Load label data from SDSS-V, matched to gaia and de-duplicated (pick best SNR)"""
    cols = ["gaia_dr3_source_id", "snr"] + LABEL_NAMES + [f"e_{n}" for n in LABEL_NAMES]
    d = fits.open(astra_file, memmap=True)[2].data
    adf = pd.DataFrame(
        {
            c: np.asarray(d[c]).astype("i8" if c == "gaia_dr3_source_id" else "f8")
            for c in cols
        }
    )
    adf = adf[adf["gaia_dr3_source_id"] > 0]
    adf = adf.sort_values("snr", ascending=False).drop_duplicates("gaia_dr3_source_id")
    adf = adf.set_index("gaia_dr3_source_id").reindex(np.asarray(gaia_ids))
    labels = adf[LABEL_NAMES].to_numpy("f8")
    label_errs = adf[[f"e_{n}" for n in LABEL_NAMES]].to_numpy("f8")
    return labels, label_errs


def load_rvs_arrays(star_type):
    """Load Haniyeh's labeled RVS sample for giants/dwarfs.

    star_mask = label_mask only (valid, finite, well-behaved ASPCAP labels).
    No color/photometry requirement, since this model never sees color data.
    NOTE: this is a different (slightly larger) star_mask than the grid
    search's `label_mask & color_mask`, so results here are NOT directly
    comparable to the "GenCannon_16_nocolor_noreweight" row already computed
    in Predict-RVS-w-MWM.py's metrics table.
    """
    tr = pd.read_pickle(EXPERIMENTS_DIR / TRAINING_SET_FILE)
    wl = np.linspace(846, 870, 961)  # nm (Gaia DR4 RVS grid)

    def stack_ma(col, fill):
        ma = np.ma.stack([np.ma.asarray(x, dtype="f8") for x in tr[col].values])
        return np.asarray(np.ma.filled(ma, fill), dtype="f8")

    fluxes = stack_ma("flux", 1.0)
    fluxes_err = stack_ma("flux_error", 1e3)
    bad = ~np.isfinite(fluxes)
    fluxes[bad] = 1.0
    fluxes_err[~np.isfinite(fluxes_err) | (fluxes_err <= 0) | bad] = 1e3

    labels, label_errs = load_astra_labels(tr["gaia_dr3_source_id"].values)

    star_mask = (
        np.isfinite(labels).all(1)
        & np.isfinite(label_errs).all(1)
        & (label_errs > 0).all(1)
        & (label_errs < 100).all(1)  # drop 9999-style filled values
    )
    print(f"[{star_type}] total stars: {len(tr)}, valid labels: {star_mask.sum()}")
    return {
        "wl": wl,
        "fluxes": fluxes,
        "fluxes_err": fluxes_err,
        "labels": labels,
        "label_errs": label_errs,
        "star_mask": star_mask,
        "source_id": tr["gaia_dr3_source_id"].to_numpy(),
    }


def split_indices(star_mask, seed=SPLIT_SEED):
    rng = np.random.default_rng(seed)
    idx = np.where(star_mask)[0]
    rng.shuffle(idx)
    n_train = len(idx) // 2
    return idx[:n_train], idx[n_train:]


def make_pollux_data(arrays):
    sm = arrays["star_mask"]
    flux = arrays["fluxes"]
    flux_err = arrays["fluxes_err"]
    return plx.data.PolluxData(
        flux=plx.data.OutputData(
            flux,
            err=flux_err,
            preprocessor=plx.data.ShiftScalePreprocessor.from_data(flux[sm]),
        ),
        label=plx.data.OutputData(
            arrays["labels"],
            err=arrays["label_errs"],
            preprocessor=plx.data.ShiftScalePreprocessor.from_data(
                arrays["labels"][sm]
            ),
        ),
    ).preprocess()


# ---------------------------------------------------------------------------
# Model: GenCannon, no color
# ---------------------------------------------------------------------------
def make_scatter_err_transform(n, scale=0.1):
    """Learned intrinsic scatter used as an `err_transform`.

    effective_err = sqrt(quoted_err**2 + s**2), s ~ HalfNormal(scale).
    """

    def scatter(err, s):
        return jnp.sqrt(err**2 + s**2)

    return FunctionTransform(
        output_size=n,
        transform=scatter,
        priors={"s": dist.HalfNormal(scale)},
        shapes={"s": (n,)},
        vmap=False,
    )


def build_gencannon(latent_size, n_flux, n_lab):
    """Generalized Cannon, no color head.

    The first `n_lab` latents ARE the labels, poly-expanded (degree 2) -> flux
    (Cannon head). The remaining `latent_size - n_lab` latents map LINEARLY ->
    flux, to absorb mis-specification / unmodeled systematics; the two flux
    contributions are summed.
    """
    n_ext = latent_size - n_lab
    assert n_ext >= 0, "latent_size must be >= n_labels for this model"

    def select_globals(z):
        return z[:n_lab]

    poly_flux = TransformSequence(
        (
            PolyFeatureTransform(degree=2, include_bias=True),
            LinearTransform(output_size=n_flux),
        )
    )

    if n_ext == 0:
        flux = poly_flux
    else:

        def sum_halves(x):
            n = x.shape[-1] // 2
            return x[:n] + x[n:]

        flux = TransformSequence(
            (
                ConcatenateTransform(
                    transforms=(
                        poly_flux,
                        LinearTransform(
                            output_size=n_flux,
                            priors={"A": dist.Normal(0.0, 0.1)},
                        ),
                    ),
                    input_sizes=(n_lab, n_ext),
                ),
                FunctionTransform(output_size=n_flux, transform=sum_halves, vmap=True),
            )
        )

    m = plx.LVM(latent_size=latent_size)
    m.register_output(
        "flux", flux, make_scatter_err_transform(n_flux, scale=0.3)
    )
    # no label err scatter: the label output IS the latent (identity slice),
    # so inflating label errors would untie latent==label during training
    m.register_output(
        "label",
        FunctionTransform(output_size=n_lab, transform=select_globals, vmap=True),
    )
    return m


def _convergence(losses, tol=1e-3, win=100):
    losses = np.asarray(losses)
    win = min(win, max(1, len(losses) // 2))
    a, b = np.mean(losses[-win:]), np.mean(losses[-2 * win : -win])
    rel = float(abs(a - b) / (abs(a) + 1e-8))
    return bool(rel < tol), rel


def compute_metrics(pred, true, err, label_names=LABEL_NAMES):
    m = {}
    for i, name in enumerate(label_names):
        d = pred[:, i] - true[:, i]
        good = np.isfinite(d)
        d, e = d[good], err[good, i]
        m[f"rmse_{name}"] = float(np.sqrt(np.mean(d**2)))
        m[f"mad_{name}"] = 1.5 * float(np.median(np.abs(d - np.median(d))))
        m[f"bias_{name}"] = float(np.mean(d))
        m[f"std_{name}"] = float(np.std(d))
    return m


def make_predicted_vs_true_plot(pred, true, label_names=LABEL_NAMES, title=None):
    n = len(label_names)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), layout="constrained")
    for i, ax in enumerate(np.atleast_1d(axes)):
        p, t = pred[:, i], true[:, i]
        good = np.isfinite(p) & np.isfinite(t)
        p, t = p[good], t[good]
        bias, std = np.mean(p - t), np.std(p - t)
        rmse = np.sqrt(np.mean((p - t) ** 2))
        lo, hi = np.nanmin(t), np.nanmax(t)
        pad = 0.05 * (hi - lo)
        lim = (lo - pad, hi + pad)
        ax.plot(t, p, **mpl_pt_style)
        ax.axline((lo, lo), slope=1, color="tab:green", zorder=-100)
        ax.set(
            xlabel=f"ASPCAP {label_names[i]}",
            ylabel=f"Predicted {label_names[i]}",
            xlim=lim,
            ylim=lim,
        )
        ax.text(
            0.05,
            0.95,
            f"bias={bias:.3g}\nstd={std:.3g}\nrmse={rmse:.3g}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=10,
        )
    if title:
        fig.suptitle(title, fontsize=18)
    return fig


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def main():
    print(f"=== GenCannon latent_size={LATENT_SIZE}, nocolor, noreweight -- {STAR_TYPE} ===")

    arrays = load_rvs_arrays(STAR_TYPE)
    train_idx, test_idx = split_indices(arrays["star_mask"])
    test_source_id = arrays["source_id"][test_idx]
    print(f"train={len(train_idx)} test={len(test_idx)}")

    data = make_pollux_data(arrays)
    train_data, test_data = data[train_idx], data[test_idx]

    n_flux = data["flux"].data.shape[1]
    n_lab = data["label"].data.shape[1]

    # latent prior: leading n_lab latents (the labels) stay unit-variance;
    # only the extra "systematics" latents are shrunk ~1/sqrt(k)
    _sig = np.full(LATENT_SIZE, 1.0 / np.sqrt(LATENT_SIZE))
    _sig[:n_lab] = 1.0
    latents_prior = dist.Normal(jnp.zeros(LATENT_SIZE), jnp.asarray(_sig))

    # --- stage 1: train on flux + label jointly ---
    print("fitting on training set...")
    model_train = build_gencannon(LATENT_SIZE, n_flux, n_lab)
    opt_params, svi = model_train.optimize(
        train_data,
        rng_key=jax.random.PRNGKey(SEED_TRAIN),
        num_steps=NUM_STEPS,
        optimizer=numpyro.optim.Adam(LR),
        latents_prior=latents_prior,
        svi_run_kwargs={"progress_bar": True},
    )
    svi.losses.block_until_ready()
    converged, rel = _convergence(svi.losses)
    print(f"train converged={converged} (tail rel. change={rel:.1e})")

    # GenCannon's label output is a paramless identity slice -- labels ARE the
    # leading latents, no learned params to look up via predict_outputs
    label_pre = train_data["label"].preprocessor
    train_pred = (
        np.asarray(opt_params["latents"])[:, :n_lab] * np.asarray(label_pre.scale)
        + np.asarray(label_pre.loc)
    )
    train_true = train_data["label"].unprocess().data

    # --- stage 2: infer test latents from flux only (labels held out) ---
    print("fitting test-set latents (flux only)...")
    model_test = build_gencannon(LATENT_SIZE, n_flux, n_lab)
    test_input = plx.data.PolluxData(flux=test_data["flux"])

    fixed_pars = {"flux": {}}
    if "data" in opt_params["flux"]:
        fixed_pars["flux"]["data"] = opt_params["flux"]["data"]
    if opt_params["flux"].get("err"):
        fixed_pars["flux"]["err"] = opt_params["flux"]["err"]

    test_opt, test_svi = model_test.optimize(
        test_input,
        rng_key=jax.random.PRNGKey(SEED_TEST),
        num_steps=NUM_STEPS,
        optimizer=numpyro.optim.Adam(LR),
        latents_prior=latents_prior,
        fixed_pars=fixed_pars,
        names=["flux"],
        svi_run_kwargs={"progress_bar": True},
    )
    test_svi.losses.block_until_ready()
    test_converged, test_rel = _convergence(test_svi.losses)
    print(f"test converged={test_converged} (tail rel. change={test_rel:.1e})")

    test_pred = (
        np.asarray(test_opt["latents"])[:, :n_lab] * np.asarray(label_pre.scale)
        + np.asarray(label_pre.loc)
    )
    test_true = test_data["label"].unprocess().data
    test_true_err = test_data["label"].unprocess().err

    # --- loss curves ---
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].plot(svi.losses)
    axes[0].set(title="train (flux + label)", xlabel="SVI step", ylabel="loss")
    axes[1].plot(test_svi.losses)
    axes[1].set(title="test (flux only)", xlabel="SVI step", ylabel="loss")
    fig.savefig(OUT_DIR / f"loss_{STAR_TYPE}.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- predicted vs. true (test set) ---
    fig = make_predicted_vs_true_plot(
        test_pred,
        test_true,
        title=f"{STAR_TYPE}: GenCannon k={LATENT_SIZE} nocolor noreweight (test)",
    )
    fig.savefig(
        OUT_DIR / f"predicted_vs_true_{STAR_TYPE}.pdf", dpi=300, bbox_inches="tight"
    )
    plt.close(fig)

    # --- metrics ---
    metrics = compute_metrics(test_pred, test_true, test_true_err)
    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(OUT_DIR / f"metrics_{STAR_TYPE}.csv", index=False)
    print(metrics_df.T)

    # --- per-star test predictions ---
    per_star = {"idx": test_idx,
                "source_id": test_source_id}
    for i, name in enumerate(LABEL_NAMES):
        per_star[f"{name}_true"] = test_true[:, i]
        per_star[f"{name}_pred"] = test_pred[:, i]
        per_star[f"{name}_residual"] = test_pred[:, i] - test_true[:, i]
    pd.DataFrame(per_star).to_csv(
        OUT_DIR / f"test_predictions_{STAR_TYPE}.csv", index=False
    )

    # --- save the fit for reuse (predict on a new unlabeled dataset later
    # without refitting -- see the "apply to target" section of
    # Predict-RVS-w-MWM.py for how to consume this) ---
    with open(OUT_DIR / f"fitted_model_{STAR_TYPE}.pkl", "wb") as f:
        pickle.dump(
            {
                "star_type": STAR_TYPE,
                "latent_size": LATENT_SIZE,
                "n_flux": n_flux,
                "n_lab": n_lab,
                "label_names": LABEL_NAMES,
                "opt_params": opt_params,
                "flux_preprocessor": data["flux"].preprocessor,
                "label_preprocessor": label_pre,
            },
            f,
        )

    print(f"done. outputs written to {OUT_DIR}")


if __name__ == "__main__":
    main()
