"""Fixed-validation rank interventions and input-dependent update measurements."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
import json
import math
from pathlib import Path
import re
from types import SimpleNamespace

import torch
from peft import PeftModel, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, GenerationConfig

from analyze_stella_weights import verified_model
from evaluate_commonsense import extract_answer, generate_prompt as evaluation_prompt
from finetune import generate_prompt as training_prompt
from stella_diagnostics import (
    Factors, ZERO_TOL, adapted_layers, difference, load_snapshot, read_factors, spectral_metrics,
    thin_svd, write_json, write_rows,
)


@contextmanager
def use_factors(layers, replacements, originals):
    def install(selected):
        for name, factors in selected.items():
            layer = layers[name]
            adapter = layer.active_adapters[0]
            layer.stella_U[adapter].weight.copy_(factors.u)
            layer.stella_Vt[adapter].weight.copy_(factors.v.mT)
            s = layer.stella_S[adapter].weight
            s.copy_(factors.s.diag() if s.ndim == 1 else factors.s)
            layer.scaling[adapter] = factors.scale
    try:
        install(replacements)
        yield
    finally:
        install(originals)


@contextmanager
def with_updates(layers, replacements):
    """Replace only the chosen operators at inference, without changing any weights."""
    handles = []
    try:
        for name, (anchor, update) in replacements.items():
            def hook(module, args, output, anchor=anchor, update=update):
                x = args[0]
                base = module.get_base_layer()(x)
                with torch.autocast(device_type=x.device.type, enabled=False):
                    delta = update.apply(x.float())
                    if anchor is not None:
                        delta = delta + anchor.apply(x.float())
                return (base.float() + delta).to(output.dtype)
            handles.append(layers[name].register_forward_hook(hook))
        yield
    finally:
        for handle in handles:
            handle.remove()


class ActivationStats:
    def __init__(self, layers, current, initial):
        self.layers = layers
        self.current = current
        self.initial = initial
        self.totals = defaultdict(lambda: [0.0, 0.0, 0.0, 0])
        self.mask = None

    def hook(self, name):
        def observe(layer, args, output):
            if self.mask is None:
                return
            x = args[0][self.mask].float()
            if not x.numel():
                return
            with torch.autocast(device_type=x.device.type, enabled=False):
                base = layer.get_base_layer()(x).float()
                update = self.current[name].apply(x)
                self.add(name, "E", "W_pre", base, update)
                if name in self.initial:
                    initial = self.initial[name].apply(x)
                    self.add(name, "D", "W_eff,0", base + initial, update - initial)
        return observe

    def add(self, name, label, reference, base, update):
        stats = self.totals[name, label, reference]
        stats[0] += base.square().sum().item()
        stats[1] += update.square().sum().item()
        stats[2] += (base * update).sum().item()
        stats[3] += base.size(0)

    def rows(self, metadata):
        for (name, label, reference), (base, update, dot, tokens) in self.totals.items():
            yield {
                "module": name, "layer": metadata[name]["layer"], "target": metadata[name]["target"],
                "matrix": label, "reference": reference, "valid_tokens": tokens,
                "sum_reference_squared": base, "sum_update_squared": update, "sum_dot": dot,
                "activation_ratio": math.sqrt(update / base) if base else None,
                "cosine": dot / math.sqrt(base * update) if base and update > ZERO_TOL**2 * base else None,
                "missing_reason": ("zero_reference_output" if not base else
                                   "update_below_tolerance" if update <= ZERO_TOL**2 * base else ""),
            }

    @contextmanager
    def active(self):
        handles = [self.layers[name].register_forward_hook(self.hook(name)) for name in self.current]
        try:
            yield self
        finally:
            self.mask = None
            for handle in handles:
                handle.remove()


def tokenized_rows(rows, tokenizer, cutoff):
    for row in rows:
        result = tokenizer(training_prompt(row), truncation=True, max_length=cutoff)
        if len(result["input_ids"]) < cutoff and result["input_ids"][-1] != tokenizer.eos_token_id:
            result["input_ids"].append(tokenizer.eos_token_id)
            result["attention_mask"].append(1)
        result["labels"] = result["input_ids"].copy()
        yield result


def label_task(row):
    """Use explicit task IDs when available; 1-5 option labels alone are ambiguous."""
    task = row.get("task") or row.get("dataset")
    answer = str(row.get("answer", ""))
    if task in {"boolq", "piqa", "social_i_qa", "hellaswag", "winogrande",
                "ARC-Challenge", "ARC-Easy", "openbookqa"}:
        return task, task
    for pattern, parser in (
        ("true|false", "boolq"), ("solution[12]", "piqa"), ("ending[1-4]", "hellaswag"),
        ("option[12]", "winogrande"), ("answer[1-5]", "ARC-Easy"),
    ):
        if re.fullmatch(pattern, answer):
            return None, parser
    return None, None


def score(model, tokenizer, rows, encoded, collator, batch_size, device, activation=None):
    loss = 0.0
    device_type = torch.device(device).type
    with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
        for offset in range(0, len(encoded), batch_size):
            examples = encoded[offset:offset + batch_size]
            batch = collator(examples).to(device)
            if activation is not None:
                activation.mask = batch["attention_mask"].bool()
            loss += model(**batch, use_cache=False).loss.item() * len(examples)
        if activation is not None:
            activation.mask = None
        totals, correct = Counter(), Counter()
        all_total, all_correct = 0, 0
        generation = GenerationConfig(
            num_beams=4, do_sample=False, pad_token_id=tokenizer.pad_token_id,
            eos_token_id=model.config.eos_token_id, bos_token_id=model.config.bos_token_id,
        )
        for row in rows:
            task, parser = label_task(row)
            if parser is None:
                continue
            tokens = tokenizer(evaluation_prompt(row["instruction"], row.get("input")),
                               return_tensors="pt", return_token_type_ids=False).to(device)
            result = model.generate(**tokens, max_new_tokens=32, generation_config=generation)
            continuation = result[0, tokens["input_ids"].shape[1]:]
            output = tokenizer.decode(continuation, skip_special_tokens=True).strip()
            hit = extract_answer(SimpleNamespace(dataset=parser), output) == str(row["answer"])
            all_total += 1
            all_correct += hit
            if task is not None:
                totals[task] += 1
                correct[task] += hit
    per_task = {task: {"count": total, "accuracy": correct[task] / total}
                for task, total in sorted(totals.items())}
    return {"loss": loss / len(rows), "accuracy": all_correct / all_total if all_total else None,
            "scored_rows": all_total,
            "macro_accuracy": sum(item["accuracy"] for item in per_task.values()) / len(per_task) if per_task else None,
            "tasks": per_task}


def rank_intervention(decomposition, rank, absolute_tol):
    left, values, right = decomposition
    numeric_rank = spectral_metrics(values.tolist(), absolute_tol)["numerical_rank"]
    effective = min(rank, numeric_rank)
    if 0 < effective < numeric_rank:
        # Rank interventions are well-defined as operators except at tied SVD boundaries.
        while effective < numeric_rank and values[effective - 1] - values[effective] <= 1e-4 * values[effective - 1]:
            effective += 1
    return (
        Factors(left[:, :effective], values[:effective].diag(), right[:, :effective], 1.0),
        effective, values[:effective].square().sum().item(), values.square().sum().item(),
    )


@torch.no_grad()
def analyze(run, model_dir, output, device, activations=False):
    train_config = verified_model(run, model_dir)["train_arguments"]
    trace = run / "diagnostics"
    catalog = json.loads((trace / "modules.json").read_text(encoding="utf-8"))
    validation = json.loads((trace / "validation.json").read_text(encoding="utf-8"))
    if not validation:
        raise ValueError("There are no saved validation examples")
    output.mkdir(parents=True, exist_ok=True)
    original = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, torch_dtype=torch.bfloat16,
        device_map={"": device},
    )
    original = prepare_model_for_kbit_training(original, use_gradient_checkpointing=False)
    model = PeftModel.from_pretrained(original, run, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    tokenizer.pad_token_id = 0
    tokenizer.padding_side = "left"
    layers = adapted_layers(model)
    eligible = {name: layers[name] for name in catalog["deep_modules"]
                if name in layers and catalog["modules"][name]["E_alias"] == "A"}
    if not eligible:
        raise ValueError("No deep layer has a verified pretrained reference")
    trained = read_snapshot_from_model(layers)
    path = trace / "initial_factors.safetensors"
    initial = {name: item.to(device) for name, item in load_snapshot(path).items()
               if name in layers} if path.is_file() else {}
    deep_initial = {name: initial[name] for name in eligible if name in initial}
    encoded = list(tokenized_rows(validation, tokenizer, train_config["cutoff_len"]))
    collator = DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, return_tensors="pt")
    results, breakdown = [], []

    def evaluate(label, context, matrix="", rank=None, kept=None, activation=None):
        print(f"Validation: {label}", flush=True)
        with context:
            stats = score(model, tokenizer, validation, encoded, collator,
                          train_config["micro_batch_size"], device, activation)
        tasks = stats.pop("tasks")
        results.append({"variant": label, "matrix": matrix, "k": rank, "energy_retained": kept, **stats})
        breakdown.extend({"variant": label, "task": task, **measure} for task, measure in tasks.items())
        write_rows(output / "validation_ablation.csv", results)
        write_rows(output / "validation_tasks.csv", breakdown)

    was_training = model.training
    model.eval()
    try:
        evaluate("pretrained", model.disable_adapter())
        if initial.keys() == layers.keys():
            evaluate("step_0", use_factors(layers, initial, trained))
        stats = ActivationStats(eligible, {name: trained[name] for name in eligible}, deep_initial) if activations else None
        evaluate("trained_full", stats.active() if stats else nullcontext(), kept=1.0, activation=stats)
        if stats is not None:
            write_rows(output / "activation_metrics.csv", list(stats.rows(catalog["modules"])))
        energies = []
        for label in ("E", "D"):
            selected = eligible if label == "E" else deep_initial
            items = {name: trained[name] if label == "E" else difference(trained[name], initial[name])
                     for name in selected}
            decomposed = {name: thin_svd(item) for name, item in items.items()}
            if not decomposed:
                continue
            for k in sorted({0, 1, 4, 8, 16, train_config["lora_r"]}):
                replace, numerator, denominator = {}, 0.0, 0.0
                for name, svd in decomposed.items():
                    threshold = ZERO_TOL * svd[1][0].item()
                    if name in initial:
                        threshold = max(threshold, ZERO_TOL * torch.linalg.matrix_norm(initial[name].core, ord=2).item())
                    truncated, take, retained, total = rank_intervention(svd, k, threshold)
                    replace[name] = (None if label == "E" else initial[name]), truncated
                    numerator += retained
                    denominator += total
                    energies.append({
                        "module": name, "matrix": label, "k": k, "k_effective": take,
                        "energy_retained": retained / total if total > threshold**2 else None,
                    })
                evaluate(f"{label}_k{k}", with_updates(layers, replace), label, k,
                         numerator / denominator if denominator else None)
        write_rows(output / "validation_energy_by_module.csv", energies)
    finally:
        model.train(was_training)
    write_json(output / "validation_metadata.json", {
        "source_run": str(run), "validation_size": len(validation),
        "adapter": "released best-validation adapter selected by the trainer",
        "loss": "same training prompt, EOS, cutoff and collator; BF16 autocast",
        "answer_metric": "generation at batch 1, 4 beams, 32 new tokens using author label extractors",
        "task_metric": "only explicit task IDs; the published commonsense_170k has none",
        "intervention_modules": list(eligible), "other_modules": "trained adapter contributions",
        "references": {"E": "W_pre", "D": "W_eff,0"},
        "missing_step_0_modules": sorted(set(eligible) - set(deep_initial)),
        "activations": "attention_mask applied to fixed validation inputs; PAD excluded",
    })


def read_snapshot_from_model(layers):
    return {
        name: Factors(current.u.clone(), current.s.clone(), current.v.clone(), current.scale)
        for name, layer in layers.items() for current in (read_factors(layer),)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--activations", action="store_true")
    options = parser.parse_args()
    analyze(options.run, options.model_dir, options.output, options.device, options.activations)
