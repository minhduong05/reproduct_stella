"""Offline weight spectra, LoRA-style projections and subspace comparisons."""

import argparse
import json
import math
from functools import cached_property
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from stella_diagnostics import (
    Factors, ZERO_TOL, difference, load_snapshot, spectral_metrics, thin_svd, write_json, write_rows,
)
from train_kaggle import inspect_model, sha256


BASELINE_SEED = 2027
RANKS = (1, 4, 8, 16, 32, 64, 128)
CLUSTER_TOL = 1e-4
POWER_TOL = 1e-3


def verified_model(run, model_dir):
    config = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    found = inspect_model(model_dir)
    if found["file_sha256"] != config["model"]["file_sha256"]:
        raise ValueError("Base model config/tokenizer/weight index differ from the training run.")
    if found["weight_file_sizes"] != config["model"]["weight_file_sizes"]:
        raise ValueError("Base checkpoint shards differ from the training run.")
    return config


def load_weight(model_dir, key):
    for name, unsharded in (
        ("model.safetensors.index.json", "model.safetensors"),
        ("pytorch_model.bin.index.json", "pytorch_model.bin"),
    ):
        index = model_dir / name
        if index.is_file():
            path = model_dir / json.loads(index.read_text(encoding="utf-8"))["weight_map"][key]
        elif (model_dir / unsharded).is_file():
            path = model_dir / unsharded
        else:
            continue
        if path.suffix == ".safetensors":
            with safe_open(str(path), framework="pt", device="cpu") as shard:
                return shard.get_tensor(key)
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)[key]
    raise FileNotFoundError(f"Cannot find checkpoint shards for {key}")


def orthogonal_noise(n, k, device, generator):
    return torch.linalg.qr(torch.randn(n, k, device=device, generator=generator),
                           mode="reduced").Q


class WeightOperator:
    def __init__(self, weight, update=None, weight_norm=None):
        self.weight = weight
        self.update = update
        self.weight_norm = (
            torch.linalg.vector_norm(weight).item() if weight_norm is None else weight_norm
        )

    def forward(self, x):
        result = self.weight @ x
        if self.update is not None:
            result = result + self.update.u @ (self.update.core @ (self.update.v.mT @ x))
        return result

    def backward(self, y):
        result = self.weight.mT @ y
        if self.update is not None:
            result = result + self.update.v @ (self.update.core.mT @ (self.update.u.mT @ y))
        return result

    @cached_property
    def frobenius(self):
        if self.update is None:
            return self.weight_norm
        item = self.update
        cross = ((item.u.mT @ self.weight @ item.v) * item.core).sum().item()
        update_norm2 = thin_svd(item)[1].square().sum().item()
        return math.sqrt(max(0.0, self.weight_norm**2 + 2 * cross + update_norm2))


def approximate_svd(operator, count, generator, iterations, oversample=8):
    """Block power iteration followed by a compact SVD and Ritz residual checks."""
    m, n = operator.weight.shape
    take = min(m, n, count + oversample)
    right = orthogonal_noise(n, take, operator.weight.device, generator)
    for _ in range(iterations):
        left = torch.linalg.qr(operator.forward(right), mode="reduced").Q
        right = torch.linalg.qr(operator.backward(left), mode="reduced").Q
    left = torch.linalg.qr(operator.forward(right), mode="reduced").Q
    x, values, yh = torch.linalg.svd(operator.backward(left).mT, full_matrices=False)
    left, right = left @ x, yh.mT
    residual = torch.maximum(
        torch.linalg.vector_norm(operator.forward(right) - left * values, dim=0),
        torch.linalg.vector_norm(operator.backward(left) - right * values, dim=0),
    ) / values.clamp_min(torch.finfo(values.dtype).tiny)
    return left, values, right, residual


def rank_with_cluster(values, requested, available):
    """Keep all directions in a tied cluster at the requested rank boundary."""
    end = min(requested, available)
    while 0 < end < available:
        high, low = values[end - 1], values[end]
        if high - low > CLUSTER_TOL * high:
            break
        end += 1
    return end


def baseline_draws(pre, at_init, singular, max_rank, generator, count):
    left, _, right, _ = singular
    m, n = pre.weight.shape
    draws = []
    for _ in range(count):
        x = orthogonal_noise(m, max_rank, pre.weight.device, generator)
        y = orthogonal_noise(n, max_rank, pre.weight.device, generator)
        draws.append((
            (x.mT @ left).square().cpu(), (y.mT @ right).square().cpu(),
            (x.mT @ pre.forward(y)).square().cpu(),
            (x.mT @ at_init.forward(y)).square().cpu(),
        ))
    return [torch.stack(which) for which in zip(*draws)]


def interval(values):
    return tuple(values.quantile(position).item() for position in (0.05, 0.5, 0.95))


def ratio(numer, denom, tol):
    return numer / denom if abs(denom) > tol else None


def snapshot_series(trace, name, initial):
    series = [(0, initial)]
    for path in sorted((trace / "snapshots").glob("step-*.safetensors")):
        step = int(path.stem.split("-")[1])
        with safe_open(str(path), framework="pt", device="cpu") as shard:
            if name + ".u" in shard.keys():
                series.append((step, Factors(
                    *(shard.get_tensor(name + "." + factor) for factor in ("u", "s", "v")),
                    shard.get_tensor(name + ".scale").item(),
                )))
    return series


def weight_row(name, meta, field, operator, values, residual, iterations):
    norm = operator.frobenius
    spectral = values[0].item()
    error = residual[0].item()
    return {
        "module": name, "layer": meta["layer"], "target": meta["target"], "weight": field,
        "frobenius": norm, "spectral": spectral, "stable_rank": ratio(norm**2, spectral**2, 0),
        "solver": "block_power_ritz_svd", "dtype": "float32", "iterations": iterations,
        "relative_residual": error, "converged": error <= POWER_TOL,
        "residual_tolerance": POWER_TOL, "missing_reason": "" if spectral else "zero_spectral_norm",
    }


def analyze_update(
    context, step, label, item, bases, operators, draws, max_k, relative_tol,
    *, include_init_reference, alignment, projections, directional, fixed_basis, relative_spectra,
):
    left, sigma, right = thin_svd(item)
    values = sigma.tolist()
    statistics = spectral_metrics(values, relative_tol)
    rank = statistics["numerical_rank"]
    pre_spectral = bases["W_pre"][1][0].item()
    relative = ratio(statistics["spectral"], pre_spectral, ZERO_TOL * operators["W_pre"].frobenius)
    relative_spectra.append({
        **context, "global_step": step, "matrix": label, "reference": "W_pre",
        "spectral": statistics["spectral"], "reference_spectral": pre_spectral,
        "relative_spectral": relative, "rank_numerical": rank,
        "reference_relative_residual": bases["W_pre"][3][0].item(),
        "missing_reason": "" if relative is not None else "reference_below_tolerance",
    })
    if not rank or not step and label == "D":
        return
    left_w, sigma_w, right_w, residual_w = bases["W_pre"]
    x, y = left.mT @ left_w, right.mT @ right_w
    power = sigma.square().sum().item()
    diagonal = (x.mT * sigma) @ y
    fixed_basis[f"{context['module']}|{step}|{label}"] = diagonal[:max_k, :max_k].cpu().contiguous()
    requested_k = [k for k in RANKS if k <= max_k]
    requested_p = sorted({p for p in (1, 4, 8, 16, context["rank"]) if p <= rank})
    base_values = sigma_w.tolist()
    for requested in requested_p:
        p = rank_with_cluster(values, requested, rank)
        for requested_top in requested_k:
            k = rank_with_cluster(base_values, requested_top, len(base_values))
            divisor = min(p, k)
            l = x[:p, :k].square().sum().item() / divisor
            r = y[:p, :k].square().sum().item() / divisor
            random_l = draws[0][:, :p, :k].sum(dim=(1, 2)) / divisor
            random_r = draws[1][:, :p, :k].sum(dim=(1, 2)) / divisor
            alignment.append({
                **context, "global_step": step, "matrix": label, "reference": "W_pre",
                "p": requested, "p_effective": p, "k": requested_top, "k_effective": k,
                "phi_left": l, "phi_right": r,
                "random_left_mean": random_l.mean().item(), "random_right_mean": random_r.mean().item(),
                "energy_output": (x[:, :k].mT * sigma).square().sum().item() / power,
                "energy_input": (y[:, :k].mT * sigma).square().sum().item() / power,
                "energy_both": diagonal[:k, :k].square().sum().item() / power,
                "reference_max_residual": residual_w[:k].amax().item(),
            })
        references = ["W_pre", "W_eff,0"] if label == "D" and include_init_reference else ["W_pre"]
        a = torch.diag(sigma[:p])
        magnitude = torch.linalg.vector_norm(a).item()
        for reference in references:
            operator = operators[reference]
            b = left[:, :p].mT @ operator.forward(right[:, :p])
            bnorm = torch.linalg.vector_norm(b).item()
            fro = operator.frobenius
            tol = ZERO_TOL * fro
            top_fro = torch.linalg.vector_norm(bases[reference][1][:p]).item()
            random = draws[2 if reference == "W_pre" else 3][:, :p, :p].sum(dim=(1, 2)).sqrt()
            lower, center, upper = interval(random)
            coherent = (label, reference) in {("E", "W_pre"), ("D", "W_eff,0")}
            p_common = {
                **context, "global_step": step, "matrix": label, "reference": reference,
                "p": requested, "p_effective": p, "covers_tied_cluster": p != requested,
            }
            projections.append({
                **p_common, "projected_frobenius": bnorm, "weight_frobenius": fro,
                "projected_relative_frobenius": ratio(bnorm, fro, 0),
                "top_weight_frobenius": top_fro,
                "random_p05": lower, "random_median": center, "random_p95": upper,
                "random_mean": random.mean().item(), "random_std": random.std(unbiased=False).item(),
                "update_top_p_frobenius": magnitude, "amplification": ratio(magnitude, bnorm, tol),
                "after_to_before": ratio(torch.linalg.vector_norm(b + a).item(), bnorm, tol) if coherent else None,
                "cosine": ratio((b * a).sum().item(), bnorm * magnitude, tol * magnitude) if coherent else None,
                "absolute_tol": tol, "missing_reason": (
                    "projected_reference_below_tolerance" if bnorm <= tol else
                    "after_requires_matching_reference" if not coherent else ""
                ),
            })
            if coherent and requested == requested_p[-1]:
                for i, (scalar, update) in enumerate(zip(b.diag().tolist(), values[:p]), 1):
                    directional.append({
                        **p_common, "basis": "update_svd", "direction": i, "before": scalar,
                        "delta": update, "after": scalar + update,
                        "basis_degenerate": (
                            (i < len(values) and abs(values[i-1] - values[i]) <= CLUSTER_TOL * values[i-1])
                            or (i > 1 and abs(values[i-2] - values[i-1]) <= CLUSTER_TOL * values[i-2])
                        ),
                    })
    if label == "E":
        for i, (before, update) in enumerate(zip(base_values[:max_k], diagonal.diag().tolist()), 1):
            directional.append({
                **context, "global_step": step, "matrix": label, "reference": "W_pre",
                "p": None, "p_effective": None, "covers_tied_cluster": False, "basis": "pretrained_svd",
                "direction": i, "before": before, "delta": update, "after": before + update,
                "basis_degenerate": False,
            })


@torch.no_grad()
def analyze(run, model_dir, output, device, max_k=128, baselines=32, iterations=12, init_reference=True):
    if not 1 <= max_k <= 128 or baselines < 1 or iterations < 1:
        raise ValueError("Use 1–128 reference directions and positive baseline/iteration counts.")
    verified_model(run, model_dir)
    trace = run / "diagnostics"
    catalog = json.loads((trace / "modules.json").read_text(encoding="utf-8"))
    initial_path = trace / "initial_factors.safetensors"
    output.mkdir(parents=True, exist_ok=True)
    if not initial_path.is_file():
        write_json(output / "analysis_metadata.json", {
            "source_run": str(run), "missing": [{"reason": "missing_step_0_factors"}],
        })
        print("Weight diagnostics skipped: no saved step-0 factors.", flush=True)
        return
    initial = load_snapshot(initial_path)
    cache = output / "weight_cache" / sha256(initial_path)[:16]
    cache.mkdir(parents=True, exist_ok=True)
    weights, alignment, projections, directional, missing, relative_spectra = [], [], [], [], [], []
    fixed, base_vectors = {}, {}
    source_dtype = getattr(torch, catalog["base_loaded_as"])
    for index, name in enumerate(catalog["deep_modules"]):
        meta = catalog["modules"][name]
        if meta["E_alias"] != "A" or meta["base_weight_key"] is None:
            missing.append({"module": name, "reason": "original_pretrained_weight_not_verified"})
            continue
        if name not in initial:
            missing.append({"module": name, "reason": "missing_step_0_factors"})
            continue
        print(f"Weight diagnostics: {name}", flush=True)
        start = initial[name].to(device)
        raw = load_weight(model_dir, meta["base_weight_key"]).to(device=device, dtype=source_dtype).float()
        pre = WeightOperator(raw)
        if not math.isclose(pre.weight_norm, meta["reference_frobenius"], rel_tol=3e-4, abs_tol=1e-6):
            raise ValueError(f"W_pre Frobenius norm differs from the recorded reference for {name}.")
        at_init = WeightOperator(raw, start, pre.weight_norm)
        operators = {"W_pre": pre, "W_eff,0": at_init}
        series = snapshot_series(trace, name, initial[name])
        max_rank = min(max_k, *raw.shape)
        generator = torch.Generator(device=device).manual_seed(BASELINE_SEED + index)
        bases = {}
        for reference, operator in operators.items():
            generator.manual_seed(BASELINE_SEED + index + (1000 if reference == "W_eff,0" else 0))
            required = max(max_rank, min(start.u.size(1) * 2, *raw.shape))
            cached_path = cache / f"L{meta['layer']}_{meta['target']}_{reference}_{required}_iter{iterations}.safetensors"
            if cached_path.is_file():
                tensors = load_file(str(cached_path), device=str(device))
                values = tuple(tensors[key] for key in ("left", "sigma", "right", "residual"))
            else:
                values = approximate_svd(operator, required, generator, iterations)
                save_file({key: value.cpu().contiguous() for key, value in
                           zip(("left", "sigma", "right", "residual"), values)}, str(cached_path))
            bases[reference] = values
            if reference == "W_pre":
                base_vectors[name] = values[1][:max_rank].cpu().contiguous()
            weights.append(weight_row(name, meta, reference, operator, values[1], values[3], iterations))

        last_step, last = series[-1]
        if last_step:
            generator.manual_seed(BASELINE_SEED + index + 2000)
            final = WeightOperator(raw, last.to(device), pre.weight_norm)
            _, values, _, residual = approximate_svd(final, required, generator, iterations)
            weights.append(weight_row(name, meta, f"W_eff,{last_step}", final, values, residual, iterations))
        else:
            missing.append({"module": name, "reason": "no_post_init_snapshot"})
        generator.manual_seed(BASELINE_SEED + 10_000 + index)
        draws = baseline_draws(pre, at_init, bases["W_pre"], min(2 * start.u.size(1), *raw.shape),
                               generator, baselines)
        threshold = ZERO_TOL * torch.linalg.matrix_norm(start.core, ord=2).item()
        context = {"module": name, "layer": meta["layer"], "target": meta["target"], "rank": meta["rank"]}
        for step, snapshot in series:
            current = snapshot.to(device)
            for label, item in (("E", current), ("D", difference(current, start))):
                if step == 0 and label == "D":
                    missing.append({"module": name, "global_step": 0, "matrix": "D", "reason": "D_0_is_zero"})
                    relative_spectra.append({
                        **context, "global_step": 0, "matrix": "D", "reference": "W_pre",
                        "spectral": 0.0, "reference_spectral": bases["W_pre"][1][0].item(),
                        "relative_spectral": ratio(0.0, bases["W_pre"][1][0].item(), ZERO_TOL * pre.frobenius),
                        "rank_numerical": 0, "reference_relative_residual": bases["W_pre"][3][0].item(),
                        "missing_reason": "" if bases["W_pre"][1][0].item() > ZERO_TOL * pre.frobenius
                        else "reference_below_tolerance",
                    })
                    continue
                analyze_update(
                    context, step, label, item, bases, operators, draws, max_rank, threshold,
                    include_init_reference=init_reference, alignment=alignment, projections=projections,
                    directional=directional, fixed_basis=fixed, relative_spectra=relative_spectra,
                )
    for name, rows in (("weight_spectra", weights), ("alignment", alignment), ("table7", projections),
                       ("directions", directional), ("relative_spectra", relative_spectra)):
        write_rows(output / f"{name}.csv", rows)
    if fixed:
        save_file(fixed, str(output / "fixed_basis.safetensors"))
        save_file(base_vectors, str(output / "pretrained_spectra.safetensors"))
    write_json(output / "analysis_metadata.json", {
        "source_run": str(run), "base_representation": f"checkpoint loaded as {source_dtype}, evaluated in FP32",
        "random_seed": BASELINE_SEED, "random_samples": baselines, "max_top_k": max_k,
        "cluster_relative_tolerance": CLUSTER_TOL, "power_residual_tolerance": POWER_TOL,
        "subspace_iteration_count": iterations, "missing": missing,
        "timepoint": "last logged post-retraction optimizer snapshot; may precede best-adapter reload",
        "outside_top_k": "unresolved aggregate; no bottom-spectrum inference",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-k", type=int, default=128)
    parser.add_argument("--baselines", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--no-init-reference", action="store_true")
    options = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    analyze(options.run, options.model_dir, options.output, options.device, options.max_k,
            options.baselines, options.iterations, not options.no_init_reference)
