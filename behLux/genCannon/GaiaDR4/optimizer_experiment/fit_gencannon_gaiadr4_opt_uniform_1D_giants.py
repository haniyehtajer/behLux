"""Fit ONE model: GenCannon, latent_size=16, no color, no reweighting.

Optimizer experiment, 1D-uniform training set: pollux's native plx.GenCannon
(the `gencannon` branch), trained with optimize_iterative()'s block
coordinate descent instead of optimize()'s SVI -- the warm-start recipe from
the GenCannon docstring, on the same training_subset_gaiadr4_giants_uniform.pkl
that run_giants_half_half_uniform.sh / fit_gencannon16_nocolor_noreweight_
gaiadr4_half_half_uniform.py uses:

    init_latents = concat([train["label"].data, zeros(n, n_extra)], axis=1)
    warm = model.optimize_iterative(train, blocks=["flux:data", "flux:err"],
                                     fixed_pars={"latents": init_latents},
                                     max_cycles=8, rng_key=key0)
    res = model.optimize_iterative(train, initial_params=warm.params,
                                    max_cycles=64, rng_key=key1)

Only the training set location differs from the 2D-uniform variants
(10k/50k/100k, same folder): this one is
training_subset_gaiadr4_giants_uniform.pkl, in
behLux/training_data/experiments/ on the cluster, not DATA_DIR. It carries
embedded labels the same way the 2D sets do, so `load_rvs_arrays` reads them
straight off the pickle (`tr[LABEL_NAMES]`) rather than joining to a separate
ASPCAP catalog. Everything else (GenCannon construction, the warm-start
recipe, metrics, plots, output files) is identical to the other three
optimizer-experiment scripts.

Stage 1 (train): pin the latents at the observed labels (zeros for the extras)
and solve only the flux coefficients and scatter in closed form (`warm`);
then unpin everything and run the full block coordinate descent from that
warm start (`res`). Stage 2 (test): same label-transfer recipe, via
optimize_iterative(blocks=["latents"], fixed_pars=...).

There is no `latents_prior` tuning here the way the SVI version has one --
optimize_iterative's own default prior is used throughout, since the warm
start already anchors the fit near the catalog labels.

Usage:
    python fit_gencannon_gaiadr4_opt_uniform_1D_giants.py

Outputs (written to ./outputs_opt_uniform_1D/, next to this script):
    loss_{STAR_TYPE}.pdf                    per-cycle loss (train + test)
    predicted_vs_true_{STAR_TYPE}.pdf       predicted vs. true labels (test set)
    metrics_{STAR_TYPE}.csv                 per-label RMSE / MAD / bias
    test_predictions_{STAR_TYPE}.csv        per-star test-set predictions
    fitted_model_{STAR_TYPE}.pkl            opt_params + preprocessors, for reuse
                                             without refitting (e.g. to predict
                                             labels for a new unlabeled dataset)
"""

import pathlib
import pickle
import warnings

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import pollux as plx

mpl_pt_style = {"ls": "none", "ms": 2.0, "alpha": 0.4, "marker": "o", "color": "k"}

# ---------------------------------------------------------------------------
# Config -- same data/model config as the SVI version.
# ---------------------------------------------------------------------------
STAR_TYPE = "giants"  # "giants" or "dwarfs"
LATENT_SIZE = 16
MAX_CYCLES_WARM = 16
MAX_CYCLES_MAIN = 128
MAX_CYCLES_TEST = 128
SEED_TRAIN = 42
SEED_TEST = 12345
SPLIT_SEED = 42

DATA_DIR = pathlib.Path(
    "/home/tajer.1/behLux/data"
)

# training_subset_gaiadr4_giants_uniform.pkl, built in behLux/training_data/experiments/
EXPERIMENTS_DIR = pathlib.Path("/home/tajer.1/behLux/behLux/training_data/experiments")
TRAINING_SET_FILE = "training_subset_gaiadr4_giants_uniform.pkl"

OUT_DIR = pathlib.Path(__file__).parent / "outputs_opt_uniform_1D"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LABELS = {
    "teff": r"$T_{\rm eff}$",
    "logg": r"$\log g$",
    "m_h_atm": "[M/H]",
    "alpha_m_atm": r"[$\alpha$/M]",
}
LABEL_NAMES = list(LABELS.keys())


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

    labels = tr[LABEL_NAMES].to_numpy("f8")
    label_errs = tr[[f"e_{n}" for n in LABEL_NAMES]].to_numpy("f8")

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
    print(f"=== GenCannon (optimizer experiment, 1D-uniform) latent_size={LATENT_SIZE}, nocolor, noreweight -- {STAR_TYPE} ===")

    arrays = load_rvs_arrays(STAR_TYPE)
    train_idx, test_idx = split_indices(arrays["star_mask"])
    test_source_id = arrays["source_id"][test_idx]
    print(f"train={len(train_idx)} test={len(test_idx)}")

    data = make_pollux_data(arrays)
    train_data, test_data = data[train_idx], data[test_idx]

    n_flux = data["flux"].data.shape[1]
    n_lab = data["label"].data.shape[1]
    n_ext = LATENT_SIZE - n_lab
    n_train = len(train_data)

    model_train = plx.GenCannon(
        label_size=n_lab,
        output_size=n_flux,
        n_extra_latents=n_ext,
        poly_degree=2,
        include_bias=True,
        extra_latents_in_poly=False,
        intrinsic_scatter={"flux": 0.3},
    )

    # Warm start: pin the latents at the observed labels (zeros for the
    # extras -- they have no catalog value to pin to) and solve only the
    # flux coefficients and scatter from that fixed starting point.
    key_warm, key_main = jax.random.split(jax.random.PRNGKey(SEED_TRAIN))
    init_latents = jnp.concatenate(
        [train_data["label"].data, jnp.zeros((n_train, n_ext))], axis=1
    )

    with warnings.catch_warnings():
        # Expected: with poly_degree > 1 the spectrum is not affine in the
        # labels, so the "latents" block can't be solved in closed form --
        # same as for a plain Cannon. The coefficient block stays exact.
        warnings.filterwarnings(
            "ignore",
            message="optimize_iterative could not use closed-form",
            category=plx.exceptions.PolluxLinearizationWarning,
        )

        print("warm start: fitting flux coefficients + scatter at fixed (label, 0) latents...")
        warm = model_train.optimize_iterative(
            train_data,
            blocks=["flux:data", "flux:err"],
            fixed_pars={"latents": init_latents},
            max_cycles=MAX_CYCLES_WARM,
            rng_key=key_warm,
        )
        print(f"warm converged={warm.converged} after {warm.n_cycles} cycles")

        # --- stage 1: full block coordinate descent from the warm start ---
        print("fitting on training set...")
        res = model_train.optimize_iterative(
            train_data,
            initial_params=warm.params,
            max_cycles=MAX_CYCLES_MAIN,
            rng_key=key_main,
        )
        print(f"train converged={res.converged} after {res.n_cycles} cycles")

    opt_params = res.params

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
    model_test = plx.GenCannon(
        label_size=n_lab,
        output_size=n_flux,
        n_extra_latents=n_ext,
        poly_degree=2,
        include_bias=True,
        extra_latents_in_poly=False,
        intrinsic_scatter={"flux": 0.3},
    )
    test_input = plx.data.PolluxData(flux=test_data["flux"])
    fixed_pars = model_train.output_pars(opt_params)

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="optimize_iterative could not use closed-form",
            category=plx.exceptions.PolluxLinearizationWarning,
        )
        test_res = model_test.optimize_iterative(
            test_input,
            blocks=["latents"],
            fixed_pars=fixed_pars,
            max_cycles=MAX_CYCLES_TEST,
            rng_key=jax.random.PRNGKey(SEED_TEST),
        )
    print(f"test converged={test_res.converged} after {test_res.n_cycles} cycles")

    test_opt = test_res.params
    test_pred = (
        np.asarray(test_opt["latents"])[:, :n_lab] * np.asarray(label_pre.scale)
        + np.asarray(label_pre.loc)
    )
    test_true = test_data["label"].unprocess().data
    test_true_err = test_data["label"].unprocess().err

    # --- loss curves (per cycle, not per SVI step) ---
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].plot(res.losses_per_cycle)
    axes[0].set(title="train (flux + label)", xlabel="cycle", ylabel="loss")
    axes[1].plot(test_res.losses_per_cycle)
    axes[1].set(title="test (flux only)", xlabel="cycle", ylabel="loss")
    fig.savefig(OUT_DIR / f"loss_{STAR_TYPE}.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- predicted vs. true (test set) ---
    fig = make_predicted_vs_true_plot(
        test_pred,
        test_true,
        title=f"{STAR_TYPE}: GenCannon (opt. exp., 1D-uniform) k={LATENT_SIZE} nocolor noreweight (test)",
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
    # without refitting) ---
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
