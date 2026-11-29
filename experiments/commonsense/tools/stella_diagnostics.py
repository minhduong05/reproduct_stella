"""Post-retraction measurements and low-rank algebra for the commonsense run."""

import csv
import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import TrainerCallback

from stella.tuner.layer import StellaLayer


DEEP_LAYERS = (0, 15, 31)
DEEP_TARGETS = ("q_proj", "v_proj", "down_proj")
RELATIVE_RANK_TOL = 1e-5
ZERO_TOL = 8 * torch.finfo(torch.float32).eps


@dataclass
class Factors:
    u: torch.Tensor
    s: torch.Tensor
    v: torch.Tensor
    scale: float

    @property
    def core(self):
        return self.s * self.scale

    def to(self, device):
        return Factors(self.u.to(device), self.s.to(device), self.v.to(device), self.scale)

    def apply(self, x):
        return ((x @ self.v) @ self.core.mT) @ self.u.mT


def difference(current, initial):
    return Factors(
        torch.cat((current.u, initial.u), dim=-1),
        torch.block_diag(current.core, -initial.core),
        torch.cat((current.v, initial.v), dim=-1),
        1.0,
    )


def thin_svd(factors):
    """Compact SVD, with singular vectors lifted back through the thin Q factors."""
    left, ru = torch.linalg.qr(factors.u, mode="reduced")
    right, rv = torch.linalg.qr(factors.v, mode="reduced")
    x, values, yh = torch.linalg.svd(ru @ factors.core @ rv.mT, full_matrices=False)
    return left @ x, values, right @ yh.mT


def paired_values(u, core, v, u0, core0, v0):
    """Read the R factors for A from the leading block of the same QR used for D."""
    rank = u.size(-1)
    ru = torch.linalg.qr(torch.cat((u, u0), dim=-1), mode="r").R
    rv = torch.linalg.qr(torch.cat((v, v0), dim=-1), mode="r").R
    both = core.new_zeros((*core.shape[:-2], 2 * rank, 2 * rank))
    both[..., :rank, :rank] = core
    both[..., rank:, rank:] = -core0
    a = torch.linalg.svdvals(ru[..., :rank, :rank] @ core @ rv[..., :rank, :rank].mT)
    d = torch.linalg.svdvals(ru @ both @ rv.mT)
    return a, d


def spectral_metrics(values, absolute_tol=0.0):
    values = list(values)
    largest = values[0] if values else 0.0
    energy = math.fsum(value * value for value in values)
    tolerance = max(absolute_tol, largest * RELATIVE_RANK_TOL)
    rank = sum(value > tolerance for value in values)
    metrics = {"frobenius": math.sqrt(energy), "spectral": largest, "numerical_rank": rank,
               "absolute_zero_tol": absolute_tol, "numerical_rank_threshold": tolerance}
    if largest <= absolute_tol or energy == 0.0:
        return dict(metrics, stable_rank=None, top1_energy=None, k90=None, k95=None,
                    spectrum_missing_reason="zero_or_below_tolerance")
    cumulative = 0.0
    k90 = k95 = None
    for index, value in enumerate(values, 1):
        cumulative += value * value
        if k90 is None and cumulative >= 0.90 * energy:
            k90 = index
        if cumulative >= 0.95 * energy:
            k95 = index
            break
    return dict(metrics, stable_rank=energy / largest**2, top1_energy=largest**2 / energy,
                k90=k90, k95=k95, spectrum_missing_reason="")


def orthogonality(basis):
    rank = basis.size(-1)
    eye = torch.eye(rank, dtype=basis.dtype, device=basis.device)
    return torch.linalg.matrix_norm(basis.mT @ basis - eye) / math.sqrt(rank)


def subspace_angles(current, initial):
    cosines = torch.linalg.svdvals(initial.mT @ current).clamp(0, 1)
    return cosines.square().mean().item(), torch.rad2deg(torch.acos(cosines)).tolist()


def energy_blocks(left, values, right, initial_left, initial_right, absolute_tol=0.0):
    """The four squared-Frobenius fractions of D in the initial U/V spaces."""
    norm2 = values.square().sum().item()
    if not values.numel() or values[0].item() <= absolute_tol or norm2 == 0:
        return None
    x = initial_left.mT @ left
    y = initial_right.mT @ right
    both = ((x * values) @ y.mT).square().sum().item()
    output = (x * values).square().sum().item()
    input_ = (y * values).square().sum().item()
    return [max(0.0, item / norm2) for item in
            (both, output - both, input_ - both, norm2 - output - input_ + both)]


def layer_id(name):
    match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
    return int(match.group(1)) if match else None


def adapted_layers(model):
    return {name: layer for name, layer in model.named_modules()
            if isinstance(layer, StellaLayer)}


def read_factors(layer):
    active = layer.active_adapters
    if len(active) != 1 or layer.merged or layer.fan_in_fan_out or layer.disable_adapters:
        raise ValueError("Diagnostics require one active, unmerged adapter on nn.Linear [out, in].")
    adapter = active[0]
    u = layer.stella_U[adapter].weight.detach().float()
    v = layer.stella_Vt[adapter].weight.detach().mT.float()
    s = layer.stella_S[adapter].weight.detach().float()
    if s.ndim == 1:
        s = s.diag()
    if tuple(layer.get_base_layer().weight.shape) != (u.size(0), v.size(0)):
        raise ValueError("Adapter factor dimensions do not match base weight [out, in].")
    return Factors(u, s, v, float(layer.scaling[adapter]))


def load_snapshot(path):
    saved = load_file(str(path))
    return {
        key[:-2]: Factors(u, saved[key[:-2] + ".s"], saved[key[:-2] + ".v"],
                          saved[key[:-2] + ".scale"].item())
        for key, u in saved.items() if key.endswith(".u")
    }


def save_snapshot(path, factors):
    values = {}
    for name, item in factors.items():
        values[name + ".u"] = item.u.detach().cpu().contiguous()
        values[name + ".s"] = item.s.detach().cpu().contiguous()
        values[name + ".v"] = item.v.detach().cpu().contiguous()
        values[name + ".scale"] = torch.tensor(item.scale, dtype=torch.float64)
    draft = path.with_suffix(".tmp")
    save_file(values, str(draft))
    draft.replace(path)


def write_rows(path, rows, *, append=False):
    if not rows:
        return
    existing = append and path.exists() and path.stat().st_size > 0
    with path.open("a" if append else "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        if not existing:
            writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_rows(path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


class StellaDiagnostics(TrainerCallback):
    def __init__(self, directory, *, every=250, resumed=False):
        if every <= 0:
            raise ValueError("Diagnostics interval must be positive")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "snapshots").mkdir(exist_ok=True)
        self.every = every
        self.resumed = resumed
        self.reference = {}
        self.seconds = 0.0

    @torch.no_grad()
    def capture_pretrained(self, model, config):
        """Called after loading/casting W and immediately before inserting adapters."""
        if self.resumed or int(os.environ.get("RANK", "0")) != 0:
            return
        start = time.perf_counter()
        self.pretrained_quantized = bool(
            getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False)
            or getattr(model, "quantization_method", None)
        )
        norms_by_device = {}
        for name, module in model.named_modules():
            if name.rsplit(".", 1)[-1] not in config.target_modules or not hasattr(module, "weight"):
                continue
            weight = module.weight
            if weight.is_floating_point() and not self.pretrained_quantized:
                norms = norms_by_device.setdefault(weight.device, [])
                norms.append((id(weight), name, weight._version,
                              torch.linalg.vector_norm(weight.detach(), dtype=torch.float32)))
        for entries in norms_by_device.values():
            norms = torch.stack([entry[3] for entry in entries]).tolist()
            for (key, name, version, _), norm in zip(entries, norms):
                self.reference[key] = name, version, norm
        self.init_mode = config.init_lora_weights
        self.pretrained_capture_interval = start, time.perf_counter()

    def save_validation(self, data):
        if int(os.environ.get("RANK", "0")) != 0:
            return
        columns = [name for name in ("instruction", "input", "output", "answer", "dataset", "task")
                   if name in data.column_names]
        write_json(self.directory / "validation.json", [row for row in data.select_columns(columns)])

    @torch.no_grad()
    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if not state.is_world_process_zero:
            return
        start = time.perf_counter()
        self.layers = adapted_layers(model)
        if not self.layers:
            raise RuntimeError("No active StelLA layers found")
        self.initial_path = self.directory / "initial_factors.safetensors"
        self.deep = {
            name for name in self.layers if layer_id(name) in DEEP_LAYERS
            and name.rsplit(".", 1)[-1] in DEEP_TARGETS
        }
        catalog_path = self.directory / "modules.json"
        current = {name: read_factors(layer) for name, layer in self.layers.items()}
        self.deep_steps = {max(1, round(state.max_steps * fraction)) for fraction in (0.01, 0.10)}
        if self.resumed:
            if not self.initial_path.is_file() or not catalog_path.is_file():
                raise RuntimeError("Resume requires the original step-0 diagnostics files")
            saved = load_snapshot(self.initial_path)
            self.catalog = json.loads(catalog_path.read_text(encoding="utf-8"))["modules"]
            if current.keys() != saved.keys() or current.keys() != self.catalog.keys():
                raise ValueError("The initial diagnostics do not match the resumed model")
            self.initial = {name: current_factor_snapshot.to(current[name].u.device)
                            for name, current_factor_snapshot in saved.items()}
        else:
            if state.global_step:
                raise RuntimeError("Step 0 must be recorded before the first optimizer step")
            self.catalog = {}
            for name, layer in self.layers.items():
                weight = layer.get_base_layer().weight
                if weight.requires_grad:
                    raise RuntimeError(f"Diagnostics expect frozen W_base for {name}")
                ref = self.reference.get(id(weight))
                unchanged = (ref is not None and ref[1] == weight._version
                             and self.init_mode in (True, "rando"))
                norm = ref[2] if unchanged else (
                    torch.linalg.vector_norm(weight.detach(), dtype=torch.float32).item()
                    if weight.is_floating_point() and not self.pretrained_quantized else None
                )
                self.catalog[name] = {
                    "layer": layer_id(name), "target": name.rsplit(".", 1)[-1],
                    "base_weight_key": f"{ref[0]}.weight" if unchanged else None,
                    "shape": list(weight.shape), "rank": current[name].u.size(-1),
                    "scale": current[name].scale, "base_dtype": str(weight.dtype),
                    "factor_dtype": str(layer.stella_U[layer.active_adapters[0]].weight.dtype),
                    "active_adapter": layer.active_adapters[0], "merged": bool(layer.merged),
                    "reference": "W_pre" if unchanged else "W_base",
                    "reference_frobenius": norm, "E_alias": "A" if unchanged else None,
                    "identity_check": "same frozen parameter/version, rando leaves W unchanged"
                    if unchanged else "W_pre equality not verified",
                }
            self.initial = {name: Factors(f.u.clone(), f.s.clone(), f.v.clone(), f.scale)
                            for name, f in current.items()}
            save_snapshot(self.initial_path, self.initial)
            write_json(catalog_path, {
                "modules": self.catalog, "deep_modules": sorted(self.deep, key=self.module_key),
                "relative_rank_tolerance": RELATIVE_RANK_TOL,
                "zero_tolerance_in_fp32_eps": 8, "norm_method": "FP32 vector norm",
                "dtype": "float32", "orientation": "[out, in]", "quantized": self.pretrained_quantized,
                "train_seed": args.seed, "validation_split_seed": 42,
                "overview_every": self.every, "deep_step_percentages": [1, 10],
                "base_loaded_as": "bfloat16" if args.bf16 else "float16",
                "initialization": self.init_mode,
            })
            print(f"Diagnostics: {len(self.layers)} active adapters, {len(self.deep)} deep modules.")
            for name in sorted(self.layers, key=self.module_key):
                item = self.catalog[name]
                print(f"  {name}: {item['shape']} r={item['rank']} scale={item['scale']}")
        if not self.resumed:
            self.timing(state, "pretrained_norm_capture", *self.pretrained_capture_interval)
        self.reference.clear()
        self.observed = {}
        for row in read_rows(self.directory / "metrics.csv"):
            self.observed.setdefault(int(row["global_step"]), set()).add(row["module"])
        snapshots = sorted((self.directory / "snapshots").glob("step-*.safetensors"))
        self.snapshots = {int(path.stem.split("-")[1]) for path in snapshots}
        before = load_snapshot(snapshots[-1]) if snapshots else {}
        self.initial_bases = {name: self.bases(self.initial[name]) for name in self.deep}
        self.previous_bases = {
            name: self.bases(before[name].to(current[name].u.device)) if name in before
            else self.initial_bases[name] for name in self.deep
        }
        self.timing(state, "start_or_resume", start)
        if not self.resumed:
            self.record(state, overview=True, snapshot=True)

    def module_key(self, name):
        return (self.catalog[name]["layer"] if self.catalog[name]["layer"] is not None else -1, name)

    @staticmethod
    def bases(factors):
        return torch.linalg.qr(factors.u, mode="reduced").Q, torch.linalg.qr(factors.v, mode="reduced").Q

    def timing(self, state, event, start, stop=None):
        elapsed = (time.perf_counter() if stop is None else stop) - start
        self.seconds += elapsed
        write_rows(self.directory / "timings.csv", [{
            "global_step": state.global_step, "event": event, "seconds": elapsed,
        }], append=True)

    def on_step_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            step = state.global_step
            last = step == state.max_steps or control.should_training_stop
            overview = step in (1, 10, 50) or step % self.every == 0 or last
            snapshot = step in self.deep_steps or last
            if overview or snapshot:
                self.record(state, overview, snapshot)

    def on_epoch_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            self.record(state, overview=True, snapshot=True)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero and logs:
            write_rows(self.directory / "trainer_log.csv", [{
                "run_id": self.directory.parent.name,
                "global_step": state.global_step, "epoch": state.epoch,
                **{name: logs.get(name) for name in ("loss", "eval_loss", "learning_rate", "grad_norm")},
            }], append=True)

    @torch.no_grad()
    def record(self, state, overview, snapshot):
        step = state.global_step
        snapshot = snapshot and step not in self.snapshots
        observed = self.observed.setdefault(step, set())
        observed_names = set(self.layers if overview else self.deep if snapshot else ()) - observed
        if not observed_names and not snapshot:
            return
        start = time.perf_counter()
        names = observed_names | self.deep if snapshot else observed_names
        current = {name: read_factors(self.layers[name]) for name in names}
        spectra, metrics = [], []
        groups = {}
        for name in sorted(observed_names, key=self.module_key):
            f = current[name]
            groups.setdefault((f.u.shape, f.v.shape, f.u.device), []).append(name)
        for group in groups.values():
            for offset in range(0, len(group), 8):
                batch = group[offset:offset + 8]
                self.measure_batch(batch, current, state, metrics, spectra)
        write_rows(self.directory / "metrics.csv", metrics, append=True)
        write_rows(self.directory / "singular_values.csv", spectra, append=True)
        observed.update(observed_names)
        if snapshot:
            if step:
                save_snapshot(self.directory / "snapshots" / f"step-{step:08d}.safetensors",
                              {name: current[name] for name in self.deep})
            self.measure_subspaces(current, state)
            self.snapshots.add(step)
        self.timing(state, "overview_and_snapshot" if overview and snapshot else
                    "overview" if overview else "snapshot", start)

    def row(self, state, name):
        module = self.catalog[name]
        return {"run_id": self.directory.parent.name, "global_step": state.global_step,
                "epoch": state.epoch, "layer": module["layer"], "module": name, "target": module["target"]}

    def measure_batch(self, names, current, state, metrics, spectra):
        u, core, v = (torch.stack([getattr(current[n], f) for n in names]) for f in ("u", "core", "v"))
        u0, core0, v0 = (torch.stack([getattr(self.initial[n], f) for n in names]) for f in ("u", "core", "v"))
        with torch.autocast(device_type=u.device.type, enabled=False):
            a, d = paired_values(u, core, v, u0, core0, v0)
            if state.global_step == 0:
                d.zero_()
            residuals = torch.stack((orthogonality(u), orthogonality(v)), dim=-1).cpu().tolist()
            a, d, initial_scale = a.cpu().tolist(), d.cpu().tolist(), torch.linalg.matrix_norm(core0, ord=2).cpu().tolist()
        for i, name in enumerate(names):
            row = self.row(state, name)
            meta = self.catalog[name]
            denominator = meta["reference_frobenius"]
            for label, values in (("A", a[i]), ("D", d[i])):
                observed = spectral_metrics(values, ZERO_TOL * initial_scale[i])
                relative = (observed["frobenius"] / denominator
                            if denominator and denominator > observed["absolute_zero_tol"] else None)
                metrics.append({
                    **row, "matrix": label, "reference": meta["reference"], "E_alias": meta["E_alias"],
                    "rank": meta["rank"], "scale": current[name].scale, "dtype": "float32",
                    "method": "batched_thin_qr_core_svd", "reference_frobenius": denominator,
                    **observed, "relative_frobenius": relative,
                    "relative_missing_reason": "" if relative is not None else "missing_or_small_reference",
                    "u_orthogonality": residuals[i][0], "v_orthogonality": residuals[i][1],
                })
                spectra.append({**row, "matrix": label, "dtype": "float32",
                                "singular_values": json.dumps(values)})

    def measure_subspaces(self, current, state):
        space, spectra = [], []
        for name in sorted(self.deep, key=self.module_key):
            item = current[name]
            initial = self.initial_bases[name]
            previous = self.previous_bases[name]
            bases = self.bases(item)
            u, u_angles = subspace_angles(bases[0], initial[0])
            v, v_angles = subspace_angles(bases[1], initial[1])
            left, d, right = thin_svd(difference(item, self.initial[name]))
            initial_scale = torch.linalg.matrix_norm(self.initial[name].core, ord=2).item()
            fractions = energy_blocks(left, d, right, *initial, ZERO_TOL * initial_scale) if state.global_step else None
            if fractions is not None and abs(sum(fractions) - 1.0) > 2e-4:
                raise RuntimeError(f"Projection energy does not add to one for {name}")
            self.previous_bases[name] = bases
            row = self.row(state, name)
            space.append({
                **row, "u_overlap_initial": u, "v_overlap_initial": v,
                "u_overlap_previous": subspace_angles(bases[0], previous[0])[0],
                "v_overlap_previous": subspace_angles(bases[1], previous[1])[0],
                "u_principal_angles_deg": json.dumps(u_angles), "v_principal_angles_deg": json.dumps(v_angles),
                **dict(zip(("inside_both", "inside_u_only", "inside_v_only", "outside_both"),
                           fractions if fractions is not None else (None,) * 4)),
                "projection_missing_reason": "" if fractions is not None else "D_is_zero_or_below_tolerance",
            })
            spectra.append({**row, "matrix": "scaled_S", "dtype": "float32",
                            "singular_values": json.dumps(torch.linalg.svdvals(item.core).tolist())})
        write_rows(self.directory / "subspaces.csv", space, append=True)
        write_rows(self.directory / "singular_values.csv", spectra, append=True)
