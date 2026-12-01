"""Compare norms and measure StelLA updates in fixed singular-vector bases."""

import argparse
import csv
from pathlib import Path
from statistics import median

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh
import torch

from analyze import COLORS, HERE, RUN, TARGETS, plot_style, plt, weight_inputs


RANDOM_DRAWS = 16


def singular_bases(weight, rank, rng):
    transposed = weight.shape[0] < weight.shape[1]
    matrix = weight.mT if transposed else weight
    size = matrix.shape[1]
    gram = matrix.mT @ matrix

    def multiply(vector):
        v = torch.from_numpy(vector).to(device=weight.device, dtype=weight.dtype)
        return (gram @ v).cpu().numpy().astype(np.float64)

    operator = LinearOperator((size, size), matvec=multiply, dtype=np.float64)
    _, vectors = eigsh(operator, k=rank + 1, which="LA", v0=rng.standard_normal(size),
                       ncv=min(size, 3 * rank + 1), tol=1e-7)
    small = torch.from_numpy(vectors).to(device=weight.device, dtype=weight.dtype)
    left, values, right_t = torch.linalg.svd(matrix @ small, full_matrices=False)
    right = small @ right_t.mT
    residual = torch.linalg.vector_norm(
        matrix.mT @ left[:, :rank] - right[:, :rank] * values[:rank], dim=0
    ) / values[:rank]
    error = residual.max().item()
    if error > 2e-4:
        raise ArithmeticError(f"Pretrained singular vectors did not converge: {error}")
    gap = (1 - values[rank] / values[rank - 1]).item()
    if transposed:
        left, right = right, left
    return left[:, :rank], values[:rank], right[:, :rank], error, gap


def direction_metrics(row, weight, u, core, vt, rng, random):
    ql, rl = torch.linalg.qr(u.double(), mode="reduced")
    qr, rr = torch.linalg.qr(vt.mT.double(), mode="reduced")
    x, sigma, yt = torch.linalg.svd(rl @ core.double() @ rr.mT, full_matrices=False)
    left = (ql @ x).to(weight.device, weight.dtype)
    right = (qr @ yt.mT).to(weight.device, weight.dtype)
    sigma = sigma.to(weight.device, weight.dtype)
    rank = sigma.numel()

    w_right = weight @ right
    projected = left.mT @ w_right
    update = torch.diag(sigma)
    combined = projected + update
    base_norm = torch.linalg.vector_norm(projected)
    delta_norm = torch.linalg.vector_norm(sigma)
    merged_norm = torch.linalg.vector_norm(combined)
    base_left, base_sigma, base_right, residual, gap = singular_bases(weight, rank, rng)
    overlap_left = base_left.mT @ left
    overlap_right = base_right.mT @ right
    update_in_base = (overlap_left * sigma) @ overlap_right.mT

    random_norms = []
    for _ in range(RANDOM_DRAWS):
        lr, rr = (
            torch.linalg.qr(torch.randn(size, rank, device=weight.device, generator=random),
                            mode="reduced").Q
            for size in weight.shape
        )
        random_norms.append(torch.linalg.vector_norm(lr.mT @ (weight @ rr)))
    random_values = torch.stack(random_norms).cpu().numpy()

    metrics = dict(
        row, rank=rank, projected_pretrained_frobenius=base_norm.item(),
        projected_delta_frobenius=delta_norm.item(), projected_merged_frobenius=merged_norm.item(),
        pretrained_top_frobenius=torch.linalg.vector_norm(base_sigma).item(),
        random_projected_frobenius_median=float(np.median(random_values)),
        random_projected_frobenius_p05=float(np.quantile(random_values, .05)),
        random_projected_frobenius_p95=float(np.quantile(random_values, .95)),
        delta_over_pretrained=(delta_norm / base_norm).item(),
        merged_over_pretrained=(merged_norm / base_norm).item(),
        pretrained_over_random=base_norm.item() / float(np.median(random_values)),
        frobenius_cosine=((projected * update).sum() / (base_norm * delta_norm)).item(),
        delta_energy_in_pretrained_top=((update_in_base / delta_norm).square().sum()).item(),
        pretrained_top1_signed_delta_change_pct=(100 * update_in_base[0, 0] / base_sigma[0]).item(),
        pretrained_svd_residual=residual, pretrained_cutoff_relative_gap=gap,
    )
    for k in (1, 4, 8, 16, 32):
        if k <= rank:
            metrics[f"input_overlap_delta_top{k}_base_top{rank}"] = (
                overlap_right[:, :k].square().sum() / k
            ).item()
            metrics[f"output_overlap_delta_top{k}_base_top{rank}"] = (
                overlap_left[:, :k].square().sum() / k
            ).item()

    mode_rows = []
    for i, (signed_base, value, input_overlap, output_overlap) in enumerate(zip(
            projected.diag().tolist(), sigma.tolist(), overlap_right.square().sum(dim=0).tolist(),
            overlap_left.square().sum(dim=0).tolist(), strict=True), 1):
        mode_rows.append(dict(
            checkpoint=row["checkpoint"], layer=row["layer"], target=row["target"], mode=i,
            pretrained_signed_response=signed_base, delta_signed_response=value,
            merged_signed_response=signed_base + value, input_overlap_pretrained_top32=input_overlap,
            output_overlap_pretrained_top32=output_overlap,
        ))
    return metrics, mode_rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_table7(rows, output):
    plot_style()
    fields = (
        "projected_pretrained_frobenius", "pretrained_top_frobenius",
        "random_projected_frobenius_median", "projected_delta_frobenius",
        "projected_merged_frobenius", "merged_over_pretrained",
    )
    groups = [([row for row in rows if row["target"] == target], target) for target in TARGETS]
    examples = ((0, "q_proj"), (1, "up_proj"), (31, "down_proj"))
    groups += [([row for row in rows if (row["layer"], row["target"]) == (layer, target)],
                f"{target} · layer {layer}") for layer, target in examples]

    fig, ax = plt.subplots(figsize=(12, 5.5))
    fig.subplots_adjust(left=.034, right=.966, top=.97, bottom=.04)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(.012, .98, r"Phép chiếu $W_0$ lên ba cặp không gian 32 chiều", fontsize=20,
            weight="bold", va="top")
    ax.text(.012, .908, "LLaMA 3 8B · StelLA checkpoint-31800 · theo cách đo của Table 7 (LoRA)",
            fontsize=10.8, color="#516474", va="top")

    ax.axhspan(.626, .842, xmin=.212, xmax=.597, color="#edf3f8")
    ax.axhspan(.626, .842, xmin=.603, xmax=.989, color="#e8f4f1")
    ax.text(.404, .797, r"Chuẩn Frobenius của $U^\top W_0 V$", ha="center", weight="bold")
    ax.text(.796, .797, r"Trong cùng cơ sở của $\Delta W$", ha="center", weight="bold")
    columns = (.278, .407, .535, .668, .798, .926)
    headers = (r"Hướng của $\Delta W$", r"Top 32 của $W_0$", "Ngẫu nhiên",
               r"$\Vert \Delta W\Vert_F$", "Chuẩn sau cộng", "Sau cộng / trước")
    ax.text(.012, .696, "Projection", weight="bold")
    for x, header in zip(columns, headers, strict=True):
        ax.text(x, .696, header, ha="center", fontsize=10)

    ax.text(.012, .593, "Trung vị qua 32 layer", weight="bold", fontsize=10, color="#526678")
    ax.text(.012, .295, "Ví dụ theo layer", weight="bold", fontsize=10, color="#526678")
    y_values = (.546, .498, .450, .402, .354, .247, .199, .151)
    for (group, label), y in zip(groups, y_values, strict=True):
        ax.hlines(y - .024, .012, .989, color="#e3e9ed", linewidth=.65)
        ax.text(.012, y, label, fontsize=11, va="center")
        for index, (x, field) in enumerate(zip(columns, fields, strict=True)):
            value = median(row[field] for row in group)
            number = f"{value:.2f}×" if index == 5 else f"{value:.3f}"
            ax.text(x, y, number.replace(".", ","), ha="center", va="center", fontsize=11,
                    color="#146760" if index == 5 else "#163048",
                    weight="bold" if index == 5 else "normal")
    ax.text(.012, .048, "Mốc ngẫu nhiên là trung vị của 16 cặp cơ sở. Cột tỷ số lấy trung vị của tỷ số từng layer.",
            fontsize=9.6, color="#516474", va="bottom")
    fig.savefig(output / "table7_stella.png", dpi=175, facecolor="white")
    plt.close(fig)


def plot_norms(norms, output):
    labels, ticks = plot_style()
    for norm, title in (("spectral", "Spectral norm"), ("frobenius", "Frobenius norm")):
        fig, axes = plt.subplots(3, 2, figsize=(11, 8.5), sharex=True, layout="constrained")
        fig.suptitle(f"{title} của ba ma trận theo layer")
        for ax, target, label in zip(axes.flat[:5], TARGETS, labels, strict=True):
            group = [row for row in norms if row["target"] == target]
            layers = [int(row["layer"]) for row in group]
            for suffix, label_w, color, style, marker in (
                ("delta", r"$\Delta W$", "#a6572a", "-", "o"),
                ("merged", r"$W_0+\Delta W$", "#176970", "-", "o"),
                ("pretrained", r"$W_0$", "#414b5b", "--", ""),
            ):
                ax.plot(layers, [float(row[f"{norm}_{suffix}"]) for row in group],
                        linestyle=style, marker=marker, color=color, label=label_w,
                        linewidth=1.4, markersize=2.8)
            ax.set(title=label, xticks=ticks, yscale="log")
            ax.tick_params(labelbottom=True)
            ax.grid(axis="y", alpha=.2)
        axes.flat[-1].axis("off")
        handles, _ = axes.flat[0].get_legend_handles_labels()
        axes.flat[-1].legend(handles=handles, loc="center", frameon=False)
        fig.supxlabel("Layer")
        fig.supylabel(f"{title} (thang log)")
        fig.savefig(output / f"{norm}_norm.png", dpi=165)
        plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, layout="constrained")
    fig.suptitle(r"Thay đổi sau khi cộng $\Delta W$ so với $W_0$")
    for ax, norm, title in zip(axes, ("spectral", "frobenius"), ("Spectral norm", "Frobenius norm")):
        for target, label, color in zip(TARGETS, labels, COLORS, strict=True):
            group = [row for row in norms if row["target"] == target]
            changes = [100 * (float(row[f"{norm}_merged"]) / float(row[f"{norm}_pretrained"]) - 1)
                       for row in group]
            ax.plot([int(row["layer"]) for row in group], changes, "o-", label=label, color=color,
                    linewidth=1.4, markersize=2.8)
        ax.axhline(0, color="#828c96", linewidth=.8, linestyle=":")
        ax.set(ylabel=f"{title} (%)", xticks=ticks)
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(ncol=5, frameon=False, loc="upper center")
    axes[-1].set_xlabel("Layer")
    fig.savefig(output / "norm_changes_pct.png", dpi=165)
    plt.close(fig)


def plot_directions(rows, modes, output):
    labels, ticks = plot_style()
    fig, axes = plt.subplots(3, 1, figsize=(10, 8.6), sharex=True, layout="constrained")
    panels = (
        ("pretrained_over_random", "Nền trong không gian cập nhật / nền chiếu ngẫu nhiên"),
        ("delta_over_pretrained", "Chuẩn cập nhật / chuẩn nền trong cùng không gian"),
        ("merged_over_pretrained", "Chuẩn sau cộng / chuẩn nền trong cùng không gian"),
    )
    for ax, (field, title) in zip(axes, panels, strict=True):
        for target, label, color in zip(TARGETS, labels, COLORS, strict=True):
            group = [row for row in rows if row["target"] == target]
            ax.plot([row["layer"] for row in group], [row[field] for row in group], "o-",
                    color=color, label=label, linewidth=1.4, markersize=2.8)
        ax.axhline(1, linestyle=":", color="#7a8793", linewidth=.9)
        ax.set(title=title, ylabel="Tỷ số", yscale="log", xticks=ticks)
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(ncol=5, frameon=False, loc="upper center")
    axes[-1].set_xlabel("Layer")
    fig.savefig(output / "directional_ratios.png", dpi=165)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(11, 5.2), sharex=True, layout="constrained")
    fig.suptitle("Độ chồng lấp giữa top 32 hướng của cập nhật và pretrained")
    overlaps = [
        100 * np.array([[row[f"{side}_overlap_delta_top32_base_top32"]
                         for row in rows if row["target"] == target] for target in TARGETS])
        for side in ("input", "output")
    ]
    limit = max(values.max() for values in overlaps)
    for ax, values, title in zip(axes, overlaps, ("Hướng đầu vào", "Hướng đầu ra"), strict=True):
        heatmap = ax.imshow(values, aspect="auto", cmap="Blues", vmin=0, vmax=limit)
        ax.set(title=title, xticks=ticks, yticks=range(len(labels)), yticklabels=labels)
    axes[-1].set_xlabel("Layer")
    fig.colorbar(heatmap, ax=axes, label="Độ chồng lấp (%)")
    fig.savefig(output / "directional_overlap.png", dpi=165)
    plt.close(fig)

    examples = ((1, "up_proj"), (31, "down_proj"))
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, layout="constrained")
    fig.suptitle(r"Đáp ứng có dấu trên các cặp hướng kỳ dị của $\Delta W$")
    for ax, (layer, target) in zip(axes, examples, strict=True):
        group = [row for row in modes if (row["layer"], row["target"]) == (layer, target)]
        for suffix, label, color in (
            ("pretrained", r"$W_0$", "#414b5b"), ("delta", r"$\Delta W$", "#a6572a"),
            ("merged", r"$W_0+\Delta W$", "#176970"),
        ):
            ax.plot([row["mode"] for row in group], [row[f"{suffix}_signed_response"] for row in group],
                    "o-", color=color, label=label, linewidth=1.4, markersize=2.8)
        ax.axhline(0, linestyle=":", color="#7a8793", linewidth=.9)
        ax.set(title=f"{target} · layer {layer}", ylabel="Đáp ứng có dấu")
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(ncol=3, loc="upper right", frameon=False)
    axes[-1].set(xlabel=r"Hạng của hướng kỳ dị trong $\Delta W$", xticks=[1, 4, 8, 12, 16, 20, 24, 28, 32])
    fig.savefig(output / "directional_modes.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--projection-cache", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(4)
    rng = np.random.default_rng(31800)
    random = torch.Generator(device=args.device).manual_seed(31800)
    with (HERE / "stable_rank.csv").open(encoding="utf-8", newline="") as stream:
        norms = list(csv.DictReader(stream))
    plot_norms(norms, HERE)
    rows, modes = [], []
    with torch.inference_mode():
        for row, weight, u, core, vt in weight_inputs(RUN, args.model_dir, args.device, 0,
                                                       args.projection_cache):
            metrics, mode_rows = direction_metrics(row, weight, u, core, vt, rng, random)
            rows.append(metrics)
            modes.extend(mode_rows)
            del weight
            if len(rows) % 10 == 0:
                print(f"Measured directions for {len(rows)} projections", flush=True)
    rows.sort(key=lambda row: (row["layer"], TARGETS.index(row["target"])))
    modes.sort(key=lambda row: (row["layer"], TARGETS.index(row["target"]), row["mode"]))
    write_csv(HERE / "direction_metrics.csv", rows)
    write_csv(HERE / "direction_modes.csv", modes)
    plot_directions(rows, modes, HERE)
    plot_table7(rows, HERE)
