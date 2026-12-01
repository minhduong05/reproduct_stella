"""Measure stable rank for the best StelLA adapter and its merged LLaMA weights."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
from time import monotonic, sleep

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from safetensors import safe_open
from scipy.sparse.linalg import LinearOperator, eigsh
import torch


HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1] / "results_fine-tune" / "stella_full_seed42_diagnostics_20261127_150759_574469"
TARGETS = ("k_proj", "v_proj", "q_proj", "up_proj", "down_proj")
COLORS = ("#27638b", "#087c76", "#6a4490", "#b85a18", "#ac3e5b")
RESIDUAL_TOL = 2e-5


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def top_singular_value(weight, rng):
    # Work on the smaller side of the normal equations.
    matrix = weight if weight.shape[0] >= weight.shape[1] else weight.mT

    def on_device(vector):
        return torch.from_numpy(vector).to(device=matrix.device, dtype=matrix.dtype)

    def multiply(vector):
        v = on_device(vector)
        return (matrix.mT @ (matrix @ v)).cpu().numpy().astype(np.float64)

    size = matrix.shape[1]
    operator = LinearOperator((size, size), matvec=multiply, dtype=np.float64)
    results = []
    for _ in range(2):
        _, vectors = eigsh(operator, k=1, which="LA", v0=rng.standard_normal(size),
                           ncv=min(size, 32), tol=1e-8)
        v = on_device(vectors[:, 0])
        u = matrix @ v
        sigma = torch.linalg.vector_norm(u).item()
        residual = torch.linalg.vector_norm(matrix.mT @ (u / sigma) - sigma * v).item() / sigma
        results.append((sigma, residual))
    sigma = max(value for value, _ in results)
    residual = max(error for _, error in results)
    disagreement = abs(results[0][0] - results[1][0]) / sigma
    if max(residual, disagreement) > RESIDUAL_TOL:
        raise ArithmeticError(f"Top singular value did not converge: {results}")
    return sigma, residual, disagreement


def dense_metrics(weight, rng, suffix):
    frob = torch.linalg.vector_norm(weight, dtype=torch.float64).item()
    spectral, residual, disagreement = top_singular_value(weight, rng)
    return {
        f"frobenius_{suffix}": frob,
        f"spectral_{suffix}": spectral,
        f"stable_rank_{suffix}": (frob / spectral) ** 2,
        f"spectral_residual_{suffix}": residual,
        f"spectral_disagreement_{suffix}": disagreement,
    }


def delta_metrics(u, core, vt):
    ru = torch.linalg.qr(u.double(), mode="r").R
    rv = torch.linalg.qr(vt.mT.double(), mode="r").R
    values = torch.linalg.svdvals(ru @ core.double() @ rv.mT)
    frob = torch.linalg.vector_norm(values).item()
    spectral = values[0].item()
    return {"frobenius_delta": frob, "spectral_delta": spectral,
            "stable_rank_delta": (frob / spectral) ** 2}


def weight_inputs(run, model_dir, device, wait_seconds, projection_cache=None):
    summary = read_json(run / "run_summary.json")
    config = read_json(run / "run_config.json")["model"]
    adapter_cfg = read_json(run / "adapter_config.json")
    adapter_path = run / "adapter_model.safetensors"
    if sha256(adapter_path) != summary["adapter_sha256"]:
        raise ValueError("Adapter SHA-256 differs from the best checkpoint export.")
    if (adapter_cfg["fan_in_fan_out"] or adapter_cfg["use_rslora"]
            or adapter_cfg["rank_pattern"] or adapter_cfg["alpha_pattern"]):
        raise ValueError("Expected fixed alpha/r scaling and [out, in] linear weights.")
    rank = adapter_cfg["r"]
    scale = adapter_cfg["lora_alpha"] / rank

    for filename, digest in config["file_sha256"].items():
        if sha256(model_dir / filename) != digest:
            raise ValueError(f"Pretrained model metadata differs from training: {filename}")
    index = read_json(model_dir / "model.safetensors.index.json")["weight_map"]
    layers = read_json(model_dir / "config.json")["num_hidden_layers"]
    jobs = {name: [] for name in config["weight_file_sizes"]}
    for layer in range(layers):
        for target in TARGETS:
            block = "self_attn" if target in TARGETS[:3] else "mlp"
            module = f"model.layers.{layer}.{block}.{target}"
            jobs[index[module + ".weight"]].append((layer, target, module))

    with safe_open(adapter_path, framework="pt", device="cpu") as adapter:
        if len(adapter.keys()) != 3 * layers * len(TARGETS):
            raise ValueError("Unexpected adapter tensor count.")
        for filename, modules in jobs.items():
            if not modules:
                continue
            path = model_dir / filename
            cached = projection_cache / filename if projection_cache else path
            end = monotonic() + wait_seconds
            while not path.is_file() and not cached.is_file() and monotonic() < end:
                sleep(5)
            use_cache = projection_cache is not None and not path.is_file()
            if not use_cache and path.stat().st_size != config["weight_file_sizes"][filename]:
                raise ValueError(f"Pretrained shard size differs from training: {filename}")
            source = cached if use_cache else path
            with safe_open(source, framework="pt", device="cpu") as shard:
                if use_cache and set(shard.keys()) != {
                    name + ".weight" for _, _, name in modules
                }:
                    raise ValueError(f"Projection cache keys differ from the training model index: {source}")
                for layer, target, module in modules:
                    key = f"base_model.model.{module}"
                    u = adapter.get_tensor(f"{key}.stella_U.weight")
                    core = adapter.get_tensor(f"{key}.stella_S.weight")
                    vt = adapter.get_tensor(f"{key}.stella_Vt.weight")
                    core = (core.diag() if core.ndim == 1 else core) * scale
                    weight = shard.get_tensor(module + ".weight").to(device=device, dtype=torch.float32)
                    if weight.shape != (u.shape[0], vt.shape[1]) or core.shape != (rank, rank):
                        raise ValueError(f"Incompatible weights or factors for {module}.")
                    row = {"checkpoint": summary["best_checkpoint"], "layer": layer, "target": target,
                           "out_features": weight.shape[0], "in_features": weight.shape[1]}
                    yield row, weight, u, core, vt
                    del weight


def collect(run, model_dir, device, wait_seconds, projection_cache=None):
    rng = np.random.default_rng(31800)
    rows = []
    for row, weight, u, core, vt in weight_inputs(run, model_dir, device, wait_seconds, projection_cache):
        row.update(delta_metrics(u, core, vt))
        row.update(dense_metrics(weight, rng, "pretrained"))
        u, core, vt = (part.to(device=device, dtype=torch.float32) for part in (u, core, vt))
        weight.addmm_(u @ core, vt)
        row.update(dense_metrics(weight, rng, "merged"))
        before, after = row["stable_rank_pretrained"], row["stable_rank_merged"]
        row["stable_rank_change"] = after - before
        row["stable_rank_change_pct"] = 100 * (after / before - 1)
        rows.append(row)
        del weight
        if len(rows) % 5 == 0:
            print(f"Measured {len(rows)} projections", flush=True)
    return sorted(rows, key=lambda row: (row["layer"], TARGETS.index(row["target"])))


def plot_style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#223349", "text.color": "#163048"})
    return [rf"$W_{{{target.removesuffix('_proj')}}}$" for target in TARGETS], [0, 5, 10, 15, 20, 25, 31]


def plot_delta(rows, output):
    labels, ticks = plot_style()
    fig, ax = plt.subplots(figsize=(10.5, 5.2), layout="constrained")
    for target, label, color in zip(TARGETS, labels, COLORS, strict=True):
        group = [row for row in rows if row["target"] == target]
        ax.plot([row["layer"] for row in group], [row["stable_rank_delta"] for row in group],
                "o-", label=label, color=color, linewidth=1.7, markersize=3.4)
    ax.set(title=r"Stable rank của $\Delta W$ theo layer", xlabel="Layer", ylabel="Stable rank",
           xticks=ticks, ylim=(0, 33))
    ax.axhline(32, color="#a1adb8", linewidth=0.9, linestyle=":")
    ax.text(31, 31.4, "Rank adapter = 32", ha="right", va="top", color="#586b7c", fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(ncol=5, loc="lower left", frameon=False)
    fig.savefig(output / "delta_stable_rank.png", dpi=180, facecolor="white")
    plt.close(fig)


def plot(rows, output):
    plot_delta(rows, output)
    labels, ticks = plot_style()
    groups = [[row for row in rows if row["target"] == target] for target in TARGETS]
    fig, axes = plt.subplots(3, 2, figsize=(11.2, 9), sharex=True, layout="constrained")
    fig.suptitle("Stable rank trước và sau fine-tune theo projection", fontsize=16)
    for ax, group, label, color in zip(axes.flat[:5], groups, labels, COLORS, strict=True):
        x = [row["layer"] for row in group]
        ax.plot(x, [row["stable_rank_pretrained"] for row in group], color="#526677",
                linestyle="--", linewidth=1.5, label=r"$W_0$")
        ax.plot(x, [row["stable_rank_merged"] for row in group], color=color,
                marker="o", markersize=2.8, linewidth=1.5, label=r"$W_0+\Delta W$")
        ax.set(title=label, xticks=ticks)
        ax.tick_params(labelbottom=True)
        ax.grid(axis="y", alpha=0.2)
    key = axes.flat[-1]
    key.axis("off")
    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    handles[1].set_color("#27638b")
    key.legend(handles, legend_labels, loc="center", frameon=False)
    fig.supxlabel("Layer")
    fig.supylabel("Stable rank")
    fig.savefig(output / "pretrained_and_merged_stable_rank.png", dpi=180, facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11.5, 3.2), layout="constrained")
    changes = np.array([[row["stable_rank_change_pct"] for row in group] for group in groups])
    limit = np.abs(changes).max()
    heatmap = ax.imshow(changes, aspect="auto", cmap="RdBu", vmin=-limit, vmax=limit)
    ax.set(title=r"Thay đổi stable rank sau khi cộng $\Delta W$",
           xlabel="Layer", xticks=ticks, yticks=range(len(labels)), yticklabels=labels)
    fig.colorbar(heatmap, ax=ax, label="So với pretrained (%)")
    fig.savefig(output / "stable_rank_change_pct.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--wait-for-shards", type=int, default=0, metavar="SECONDS")
    parser.add_argument("--projection-cache", type=Path, help="Safetensors with only the selected weights")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    args.output.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        rows = collect(args.run, args.model_dir, args.device, args.wait_for_shards, args.projection_cache)
    with (args.output / "stable_rank.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, args.output)
