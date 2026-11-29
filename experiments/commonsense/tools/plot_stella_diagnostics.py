"""Render diagnostics from saved CSV and safetensors files, without loading LLaMA."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from safetensors.numpy import load_file


COLORS = {"A": "#176b87", "D": "#c75528", "E": "#176b87", "scaled_S": "#6b4aa0"}
COMPONENTS = ["inside_both", "inside_u_only", "inside_v_only", "outside_both"]
COMPONENT_LABELS = ["inside U₀ and V₀", "inside U₀ only", "inside V₀ only", "outside both"]


def table(path):
    if not path.is_file() or not path.stat().st_size:
        return pd.DataFrame()
    return pd.read_csv(path).drop_duplicates()


def save(fig, path, title):
    fig.suptitle(title, fontweight="semibold")
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def labels(plot, side, bottom="Optimizer step"):
    plot.set(xlabel=bottom, ylabel=side)
    plot.grid(alpha=.22)


def legend(ax, **options):
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(frameon=False, fontsize=8, **options)


def available_layers(frame):
    return sorted(int(layer) for layer in frame.layer.dropna().unique())


def overview(metrics, output):
    latest = metrics[metrics.global_step == metrics.global_step.max()]
    layer_order = available_layers(metrics)
    target_order = sorted(metrics.target.unique())
    if not layer_order:
        return
    for key, title in (("stable_rank", "Stable rank"), ("k90", "Modes for 90% energy"),
                       ("relative_frobenius", "Frobenius norm relative to reference")):
        fig, axes = plt.subplots(1, 2, figsize=(10, 8), layout="constrained")
        bound = latest[key].max()
        vmax = float(bound) if pd.notna(bound) and bound > 0 else 1.0
        for ax, label in zip(axes, ("A", "D")):
            data = latest[latest.matrix == label]
            matrix = data.pivot_table(index="layer", columns="target", values=key).reindex(
                index=layer_order, columns=target_order
            )
            im = ax.imshow(matrix, vmin=0, vmax=vmax, aspect="auto", cmap="viridis")
            ax.set(xticks=range(len(target_order)), xticklabels=target_order,
                   yticks=range(len(layer_order)), yticklabels=layer_order,
                   ylabel="Decoder layer (0-based)", title=label)
            ax.tick_params(axis="x", labelrotation=33)
        reference = " · reference: " + "/".join(sorted(latest.reference.dropna().unique())) if key == "relative_frobenius" else ""
        fig.colorbar(im, ax=axes, shrink=.75)
        save(fig, output / f"overview_{key}.png",
             f"{title} at optimizer step {int(latest.global_step.max()):,}{reference}")


def trajectories(metrics, spaces, output, layer):
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    sub = metrics[metrics.layer == layer].sort_values("global_step")
    for ax, (key, title) in zip(axes.flat, (
        ("stable_rank", "Stable rank"), ("frobenius", "Frobenius norm"),
        ("spectral", "Spectral norm"), ("relative_frobenius", "Relative Frobenius norm"),
    )):
        for (target, label), rows in sub.groupby(["target", "matrix"]):
            ax.plot(rows.global_step, rows[key], marker=".", ms=3,
                    ls="-" if label == "A" else "--", label=f"{target} {label}")
        labels(ax, title)
    orth = axes[1, 1]
    for target, rows in sub[sub.matrix == "A"].groupby("target"):
        for metric, style in (("u_orthogonality", "-"), ("v_orthogonality", "--")):
            orth.plot(rows.global_step, rows[metric].replace(0, np.nan), ls=style, label=f"{target} {metric[0].upper()}")
    orth.set_yscale("log")
    labels(orth, "Orthogonality error")
    overlap = axes[1, 2]
    if not spaces.empty:
        for target, rows in spaces[spaces.layer == layer].sort_values("global_step").groupby("target"):
            for which, style in (("u", "-"), ("v", "--")):
                overlap.plot(rows.global_step, rows[f"{which}_overlap_initial"], marker="o", ms=3,
                             ls=style, label=f"{target} {which.upper()}")
    labels(overlap, "Overlap with initial subspace")
    for ax in axes.flat:
        ax.set_xscale("symlog", linthresh=20)
    for ax in (axes[0, 0], orth, overlap):
        legend(ax, ncol=2)
    save(fig, output / f"trajectory_layer_{layer:02d}.png", f"Optimizer trajectory · layer {layer}")


def spectra_and_blocks(spectra, metrics, spaces, output, layer):
    selected = spaces[spaces.layer == layer]
    for target, samples in selected.groupby("target"):
        steps = sorted(samples.global_step.unique())
        rows = spectra[(spectra.layer == layer) & (spectra.target == target)
                       & (spectra.global_step.isin(steps))]
        valid_d = set(metrics.loc[(metrics.layer == layer) & (metrics.target == target)
                                  & (metrics.matrix == "D") & metrics.stable_rank.notna(), "global_step"])
        colors = dict(zip(steps, plt.colormaps["tab10"].colors))
        fig, axes = plt.subplots(4, 2, figsize=(10, 11), layout="constrained")
        core_steps, core_k90 = [], []
        for row, name in enumerate(("A", "D", "scaled_S")):
            for entry in rows[rows.matrix == name].sort_values("global_step").itertuples():
                values = np.array(json.loads(entry.singular_values), dtype=float)
                index = np.arange(1, len(values) + 1)
                label = f"step {entry.global_step:,}"
                color = colors[entry.global_step]
                axes[row, 0].plot(index, values, lw=1.4, label=label, color=color)
                total = np.square(values).sum()
                if total > 0 and (name != "D" or entry.global_step in valid_d):
                    retained = np.cumsum(np.square(values)) / total
                    axes[row, 1].plot(index, retained, lw=1.4, label=label, color=color)
                    if name == "scaled_S":
                        core_steps.append(entry.global_step)
                        core_k90.append(np.searchsorted(retained, .9) + 1)
            labels(axes[row, 0], f"{name} singular value", "Mode index")
            labels(axes[row, 1], f"{name} retained energy", "Mode index")
            axes[row, 1].axhline(.9, color="#59636c", lw=.75, ls=":")
        legend(axes[0, 1], ncol=2)
        axes[3, 0].plot(core_steps, core_k90, "o-", color=COLORS["scaled_S"])
        axes[3, 0].yaxis.set_major_locator(MaxNLocator(integer=True))
        labels(axes[3, 0], "Scaled S modes for 90% energy")
        ordered = samples.sort_values("global_step")
        for basis, style in (("u", "-"), ("v", "--")):
            axes[3, 1].plot(ordered.global_step, 1 - ordered[f"{basis}_overlap_initial"],
                            marker="o", ls=style, label=basis.upper())
        labels(axes[3, 1], "Subspace drift (1 − overlap)")
        axes[3, 1].set_ylim(bottom=0)
        legend(axes[3, 1])
        save(fig, output / f"spectra_L{layer}_{target}.png", f"Update and scaled-core spectra · L{layer} {target}")

        nonzero = samples.dropna(subset=COMPONENTS).sort_values("global_step")
        if not nonzero.empty:
            fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
            bottom = np.zeros(len(nonzero))
            for key, label, color in zip(COMPONENTS, COMPONENT_LABELS,
                                         ("#176b87", "#70b3a8", "#eca55c", "#ab4f62")):
                ax.bar(range(len(nonzero)), nonzero[key], bottom=bottom, label=label, color=color)
                bottom += nonzero[key].to_numpy()
            ax.set(xticks=range(len(nonzero)), xticklabels=[f"{int(step):,}" for step in nonzero.global_step],
                   ylim=(0, 1.02), xlabel="Optimizer step", ylabel="Fraction of squared D norm")
            legend(ax, ncol=2, loc="lower center", bbox_to_anchor=(.5, -.44))
            save(fig, output / f"projection_energy_L{layer}_{target}.png",
                 f"D energy in initial U/V spaces · L{layer} {target}")


def offline_weights(offline, output, layer):
    align = table(offline / "alignment.csv")
    tab7 = table(offline / "table7.csv")
    direction = table(offline / "directions.csv")
    weights = table(offline / "weight_spectra.csv")
    spectral = table(offline / "relative_spectra.csv")
    if not weights.empty:
        frames = weights[weights.layer == layer]
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
        for ax, key in zip(axes, ("frobenius", "spectral", "stable_rank")):
            for target, rows in frames.groupby("target"):
                ax.plot(rows.weight, rows[key], "o-", label=target)
            ax.set_ylabel(key.replace("_", " "))
            ax.tick_params(axis="x", labelrotation=22)
        legend(axes[0])
        save(fig, output / f"weight_spectra_L{layer}.png", f"Pretrained and effective weight · L{layer}")
    if not spectral.empty and not spectral[spectral.layer == layer].empty:
        fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
        for (target, matrix), rows in spectral[spectral.layer == layer].groupby(["target", "matrix"]):
            rows = rows.sort_values("global_step")
            ax.plot(rows.global_step, rows.relative_spectral, marker=".",
                    ls="-" if matrix == "E" else "--", label=f"{target} {matrix}")
        labels(ax, "Spectral norm relative to W_pre")
        legend(ax, ncol=2)
        save(fig, output / f"relative_spectral_L{layer}.png", f"Relative spectral norm · L{layer}")
    if align.empty or align[align.layer == layer].empty:
        return
    final = align[align.layer == layer].global_step.max()
    for (target, label), rows in align[(align.layer == layer) & (align.global_step == final)].groupby(["target", "matrix"]):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
        left_delta = rows.phi_left - rows.random_left_mean
        right_delta = rows.phi_right - rows.random_right_mean
        bound = max(left_delta.abs().max(), right_delta.abs().max(), 1e-6)
        for side, cells in zip(("left", "right"), axes):
            measured = rows.pivot(index="p", columns="k", values=f"phi_{side}")
            baseline = rows.pivot(index="p", columns="k", values=f"random_{side}_mean")
            for ax, matrix, title in zip(cells, (measured, baseline, measured - baseline),
                                         ("Observed", "Random mean", "Observed − random")):
                if ax is cells[2]:
                    difference_plot = ax.imshow(matrix, aspect="auto", origin="lower", vmin=-bound,
                                                vmax=bound, cmap="RdBu_r")
                else:
                    overlap_plot = ax.imshow(matrix, aspect="auto", origin="lower", vmin=0, vmax=1, cmap="magma")
                ax.set(xticks=range(matrix.shape[1]), xticklabels=matrix.columns,
                       yticks=range(matrix.shape[0]), yticklabels=matrix.index,
                       xlabel="Pretrained top k", ylabel="Requested update p", title=f"{title} · {side}")
        fig.colorbar(overlap_plot, ax=axes[:, :2], shrink=.8)
        fig.colorbar(difference_plot, ax=axes[:, 2], shrink=.8)
        save(fig, output / f"lora_overlap_L{layer}_{target}_{label}.png",
             f"{label} vs pretrained subspaces · L{layer} {target} · step {int(final):,}")
        unique = rows.sort_values("k").drop_duplicates("k")
        fig, ax = plt.subplots(figsize=(6.8, 3.4), layout="constrained")
        for key in ("energy_output", "energy_input", "energy_both"):
            ax.plot(unique.k, unique[key], "o-", label=key.replace("energy_", ""))
        ax.set_ylim(0, 1.02)
        labels(ax, f"Fraction of {label} energy", "Pretrained top k")
        legend(ax)
        save(fig, output / f"pretrained_energy_L{layer}_{target}_{label}.png",
             f"Update energy in pretrained directions · L{layer} {target}")

    if not tab7.empty:
        selected = tab7[(tab7.layer == layer) & (tab7.global_step == final)]
        for (target, label, reference), rows in selected.groupby(["target", "matrix", "reference"]):
            rows = rows.sort_values("p")
            fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
            x = rows.p.to_numpy(float)
            axes[0].plot(x, rows.projected_frobenius, "o-", label="Update basis")
            axes[0].plot(x, rows.top_weight_frobenius, "o-", label="Reference top basis")
            axes[0].plot(x, rows.random_median, "o-", label="Random median")
            axes[0].fill_between(x, rows.random_p05.to_numpy(float), rows.random_p95.to_numpy(float),
                                 alpha=.18, label="Random 5–95%")
            labels(axes[0], "Projected reference Frobenius norm", "Requested p")
            legend(axes[0])
            axes[1].plot(x, rows.amplification, "o-", label="Update / projected reference")
            labels(axes[1], "Amplification ratio", "Requested p")
            save(fig, output / f"table7_L{layer}_{target}_{label}_{reference}.png",
                 f"LoRA Table 7-style projection · {label} on {reference} · L{layer} {target}")

    if not direction.empty:
        selected = direction[(direction.layer == layer) & (direction.global_step == final)]
        for (target, label, basis), rows in selected.groupby(["target", "matrix", "basis"]):
            rows = rows[(~rows.basis_degenerate.astype(bool)) & (rows.direction <= 32)]
            if rows.empty:
                continue
            fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
            for field in ("before", "after", "delta"):
                ax.plot(rows.direction, rows[field], "o-", ms=3, label=field)
            labels(ax, "Signed projected response", "Basis direction (not an effective singular value)")
            legend(ax)
            save(fig, output / f"directions_L{layer}_{target}_{label}_{basis}.png",
                 f"Directional response · {label} · L{layer} {target} · {basis}")

    fixed_path = offline / "fixed_basis.safetensors"
    if fixed_path.is_file():
        tensors = load_file(str(fixed_path))
        displayed = [(key.split("|")[0].rsplit(".", 1)[-1], value[:32, :32]) for key, value in tensors.items()
                     if f".layers.{layer}." in key and key.endswith(f"|{int(final)}|E")]
        if displayed:
            fig, axes = plt.subplots(1, len(displayed), figsize=(4 * len(displayed), 4), squeeze=False,
                                     layout="constrained")
            vmax = max(np.abs(matrix).max() for _, matrix in displayed) or 1
            for ax, (target, matrix) in zip(axes.flat, displayed):
                im = ax.imshow(matrix, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal")
                ax.set(xlabel="Pretrained input direction", ylabel="Pretrained output direction", title=target)
            fig.colorbar(im, ax=axes, shrink=.7)
            save(fig, output / f"fixed_basis_L{layer}.png", f"Signed E in pretrained directions · L{layer}")


def validation_plots(offline, output, layers):
    data = table(offline / "validation_ablation.csv")
    if not data.empty:
        metrics = (("accuracy", "Accuracy"), ("loss", "Validation loss"), ("energy_retained", "Energy retained"))
        fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
        for ax, (key, label) in zip(axes, metrics):
            for matrix, rows in data.dropna(subset=["k"]).sort_values("k").groupby("matrix"):
                ax.plot(rows.k, rows[key], "o-", label=matrix, color=COLORS.get(matrix))
            for row in data[data.k.isna()].itertuples():
                value = getattr(row, key)
                if pd.notna(value):
                    ax.axhline(value, ls="--", lw=1, label=row.variant)
            labels(ax, label, "Requested retained rank k")
        legend(axes[0], ncol=2)
        save(fig, output / "validation_rank_ablation.png", "Fixed validation · rank intervention vs full adapter")

    activation = table(offline / "activation_metrics.csv")
    if activation.empty:
        return
    for layer in layers:
        selected = activation[activation.layer == layer]
        if selected.empty:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
        for ax, key in zip(axes, ("activation_ratio", "cosine")):
            values = selected.pivot_table(index="target", columns="matrix", values=key)
            if not values.empty:
                values.plot.bar(ax=ax, rot=20)
            labels(ax, key.replace("_", " "), "Projection")
        save(fig, output / f"activation_metrics_L{layer}.png", f"Input-dependent update · padding excluded · L{layer}")


def plot(run, offline, output, focus):
    output.mkdir(parents=True, exist_ok=True)
    trace = run / "diagnostics"
    metrics, spectra, spaces = (table(trace / name) for name in ("metrics.csv", "singular_values.csv", "subspaces.csv"))
    if metrics.empty:
        print("No saved training diagnostics in this run.")
        return
    overview(metrics, output)
    tracked = available_layers(spaces) if not spaces.empty else available_layers(metrics)
    if not tracked:
        return
    focus = min(tracked, key=lambda layer: abs(layer - focus))
    for layer in tracked if not spaces.empty else [focus]:
        trajectories(metrics, spaces, output, layer)
        if not spectra.empty and not spaces.empty:
            spectra_and_blocks(spectra, metrics, spaces, output, layer)
    logs = table(trace / "trainer_log.csv")
    if not logs.empty:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
        for key in ("loss", "eval_loss"):
            data = logs.dropna(subset=[key])
            axes[0].plot(data.global_step, data[key], ".-", label=key)
        data = logs.dropna(subset=["learning_rate"])
        axes[1].plot(data.global_step, data.learning_rate, ".-")
        labels(axes[0], "Loss")
        labels(axes[1], "Learning rate")
        legend(axes[0])
        save(fig, output / "training_curves.png", "Loss and learning rate")
    weight_dir, validation_dir = offline / "weights", offline / "validation"
    ordered_layers = [focus, *(layer for layer in tracked if layer != focus)]
    for layer in ordered_layers:
        offline_weights(weight_dir, output, layer)
    validation_plots(validation_dir, output, ordered_layers)
    print(f"Plots written to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--offline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--focus", type=int, default=15)
    options = parser.parse_args()
    plot(options.run, options.offline, options.output, options.focus)
