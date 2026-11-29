"""Run the LLaMA3-8B commonsense training configuration on a Kaggle GPU."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import platform
import random
import shutil
import subprocess
import time
from zipfile import ZipFile

import torch
from transformers import TrainerCallback

from finetune import train
from stella_diagnostics import StellaDiagnostics, read_rows, write_rows


TRAINABLE_PARAMS = 56_786_944
FULL_RUN_STEPS = 31_932
SEED = 42
RUN_PROFILES = {
    "smoke": (96, 16, 1, 2),
    "timing": (3_320, 120, 1, 200),
    "full": (None, 120, 3, 200),
}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def inspect_model(model_dir):
    config_path = model_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected_config = {
        "model_type": "llama",
        "hidden_size": 4096,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "intermediate_size": 14336,
        "vocab_size": 128256,
    }
    if any(config.get(key) != expected for key, expected in expected_config.items()):
        raise ValueError(f"Expected Meta Llama 3 8B Transformers files at {model_dir}")

    files = ["config.json", "tokenizer.json", "tokenizer_config.json"]
    if (model_dir / "generation_config.json").is_file():
        files.append("generation_config.json")
    for index_name, single_name in (
        ("model.safetensors.index.json", "model.safetensors"),
        ("pytorch_model.bin.index.json", "pytorch_model.bin"),
    ):
        index = model_dir / index_name
        if index.is_file():
            names = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
            files.append(index_name)
            break
        if (model_dir / single_name).is_file():
            names = [single_name]
            break
    else:
        raise FileNotFoundError(f"No Transformers weights found in {model_dir}")
    weights = {name: (model_dir / name).stat().st_size for name in names}
    if not weights or any(size == 0 for size in weights.values()):
        raise ValueError("The model weight files are incomplete")
    return {
        "local_path": str(model_dir),
        "reference": "metaresearch/llama-3/transformers/8b-hf/1",
        "file_sha256": {name: sha256(model_dir / name) for name in files},
        "weight_file_sizes": weights,
    }


def inspect_gpu():
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select one GPU RTX PRO 6000 in Kaggle Session options.")
    device = torch.cuda.get_device_properties(0)
    if "RTX PRO 6000" not in device.name.upper() or device.total_memory < 85 * 1024**3:
        raise RuntimeError(f"Expected the full 96 GB RTX PRO 6000, found {device.name}.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("PyTorch cannot use BF16 on this GPU.")
    test = torch.ones((32, 32), device="cuda", dtype=torch.bfloat16)
    if not torch.isfinite(test @ test).all().item():
        raise RuntimeError("BF16 matrix multiplication failed.")
    matrices = torch.randn((2, 4096, 32), device="cuda", dtype=torch.float32)
    singular_values = torch.linalg.svd(matrices, full_matrices=False, driver="gesvda").S
    if not torch.isfinite(singular_values).all().item():
        raise RuntimeError("CUDA gesvda produced non-finite singular values.")
    return {
        "name": device.name,
        "vram_bytes": device.total_memory,
        "compute_capability": torch.cuda.get_device_capability(),
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        ).strip(),
        "torch": str(torch.__version__),
        "torch_cuda": torch.version.cuda,
    }


class TrainingAudit(TrainerCallback):
    def __init__(self, deadline):
        self.deadline = deadline
        self.stopped_for_time = False

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        count, total = model.get_nb_trainable_parameters()
        if count != TRAINABLE_PARAMS:
            raise RuntimeError(f"Expected {TRAINABLE_PARAMS:,} trainable parameters, got {count:,}.")
        if time.time() >= self.deadline:
            raise TimeoutError("The training time budget expired during setup.")
        self.started = time.monotonic()
        self.parameter_counts = {"trainable": count, "total": total}

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step < state.max_steps and time.time() >= self.deadline:
            self.stopped_for_time = True
            print("Training deadline reached. Saving a checkpoint before stopping.", flush=True)
            control.should_save = True
            control.should_training_stop = True
        return control

    def on_train_end(self, args, state, control, **kwargs):
        self.result = {
            "steps_completed": state.global_step,
            "steps_planned": state.max_steps,
            "best_checkpoint": Path(state.best_model_checkpoint).name if state.best_model_checkpoint else None,
            "best_validation_loss": state.best_metric,
            "training_seconds": time.monotonic() - self.started,
            "stopped_for_time": self.stopped_for_time,
            "parameter_counts": self.parameter_counts,
        }


def resume_training(previous, output, config, model, manifest, diagnostics_every):
    previous_config = json.loads((previous / "run_config.json").read_text(encoding="utf-8"))
    if previous_config["mode"] != "full":
        raise ValueError("Resume needs the output of a full-mode run")
    old_args = previous_config["train_arguments"]
    if any(old_args.get(k) != v for k, v in config.items() if k not in {"base_model", "data_path", "output_dir"}):
        raise ValueError("The previous training hyperparameters or seed differ")
    if (previous_config["model"]["file_sha256"] != model["file_sha256"]
            or previous_config["model"]["weight_file_sizes"] != model["weight_file_sizes"]
            or previous_config["input"]["train_sha256"] != manifest["train_sha256"]):
        raise ValueError("The previous dataset or base model differs")
    if bool(previous_config.get("diagnostics_enabled")) != (diagnostics_every is not None):
        raise ValueError("Keep the previous run's diagnostics setting when resuming")
    trace = previous / "diagnostics"
    if diagnostics_every is not None:
        if not (trace / "initial_factors.safetensors").is_file():
            raise FileNotFoundError("The previous run has no original step-0 factors")
        catalog = json.loads((trace / "modules.json").read_text(encoding="utf-8"))
        if diagnostics_every != catalog["overview_every"]:
            raise ValueError("Keep the previous run's diagnostics interval when resuming")
    files = ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth", "adapter_config.json")
    checkpoints = [
        path for path in previous.glob("checkpoint-*") if path.name[11:].isdigit()
        and all((path / name).is_file() for name in files)
        and any(path.glob("adapter_model.*"))
    ]
    if not checkpoints:
        raise FileNotFoundError("No checkpoint contains adapter, optimizer, scheduler and RNG state")
    latest = max(checkpoints, key=lambda path: int(path.name[11:]))
    state = json.loads((latest / "trainer_state.json").read_text(encoding="utf-8"))
    step = state["global_step"]
    if step >= FULL_RUN_STEPS:
        raise ValueError("This checkpoint already reached the full-run step count")
    best = state.get("best_model_checkpoint")
    selected = {latest}
    if best:
        selected.add(previous / Path(best).name)
    for old in selected:
        new = output / old.name
        shutil.copytree(old, new)
        state_path = new / "trainer_state.json"
        checkpoint_state = json.loads(state_path.read_text(encoding="utf-8"))
        if checkpoint_state.get("best_model_checkpoint"):
            checkpoint_state["best_model_checkpoint"] = str(output / Path(checkpoint_state["best_model_checkpoint"]).name)
        write_json(state_path, checkpoint_state)
    if diagnostics_every is not None:
        target = output / "diagnostics"
        target.mkdir()
        (target / "snapshots").mkdir()
        for name in ("initial_factors.safetensors", "modules.json"):
            shutil.copy2(trace / name, target / name)
        for name in ("metrics.csv", "singular_values.csv", "subspaces.csv", "timings.csv", "trainer_log.csv"):
            rows = [row for row in read_rows(trace / name) if int(row["global_step"]) <= step]
            write_rows(target / name, rows)
        for path in (trace / "snapshots").glob("step-*.safetensors"):
            if int(path.stem.split("-")[1]) <= step:
                shutil.copy2(path, target / "snapshots" / path.name)
    print(f"Resuming optimizer, scheduler and RNG state from step {step:,}.", flush=True)
    return str(output / latest.name), step


def run(args):
    profile = RUN_PROFILES[args.mode]
    sample_size, validation_size, epochs, checkpoint_steps = profile
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    train_file = args.manifest.parent / manifest["train_file"]
    if sha256(train_file) != manifest["train_sha256"]:
        raise ValueError(f"Dataset checksum did not match the Input manifest: {train_file}")

    start = time.monotonic()
    gpu = inspect_gpu()
    model = inspect_model(args.model_dir)
    packages = {name: version(name) for name in manifest["pinned_packages"]}
    if packages != manifest["pinned_packages"]:
        raise RuntimeError(f"Dependency versions differ from the Input manifest: {packages}")
    print(json.dumps({"gpu": gpu, "packages": packages, "model": model}, indent=2), flush=True)

    if sample_size is not None:
        with train_file.open(encoding="utf-8") as file:
            rows = json.load(file)
        train_file = args.temp_dir / f"{args.mode}_train.json"
        sample = random.Random(SEED).sample(rows, sample_size)
        train_file.write_text(json.dumps(sample, ensure_ascii=False), encoding="utf-8")

    config = {
        "base_model": str(args.model_dir),
        "data_path": str(train_file),
        "output_dir": str(args.output_dir),
        "adapter_name": "stella",
        "batch_size": 16,
        "micro_batch_size": 8,
        "num_epochs": epochs,
        "optimizer": "adamw",
        "learning_rate": 0.0005,
        "weight_decay": 0.0,
        "lr_scheduler_type": "linear",
        "cutoff_len": 256,
        "val_set_size": validation_size,
        "eval_step": checkpoint_steps,
        "save_step": checkpoint_steps,
        "bf16": True,
        "fp16": False,
        "lora_r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "up_proj", "down_proj"],
        "stella_retraction": "polar",
        "stella_init": "rando",
        "stella_diag_s": False,
        "stella_grad_scaling": True,
        "seed": SEED,
        "local_files_only": True,
        "report_to": "none",
    }
    use_diagnostics = getattr(args, "diagnostics", False)
    diagnostics_every = args.diagnostics_every if use_diagnostics else None
    resume_run = getattr(args, "resume_run", None)
    checkpoint, resume_step = None, 0
    if resume_run:
        if args.mode != "full":
            raise ValueError("Resume is available in full mode")
        checkpoint, resume_step = resume_training(
            resume_run, args.output_dir, config, model, manifest, diagnostics_every,
        )
    write_json(
        args.output_dir / "run_config.json",
        {
            "mode": args.mode,
            "python": platform.python_version(),
            "model": model,
            "gpu": gpu,
            "packages": packages,
            "input": manifest,
            "train_arguments": config,
            "diagnostics_enabled": use_diagnostics,
            "resume_step": resume_step,
        },
    )
    audit = TrainingAudit(args.deadline)
    diagnostics = StellaDiagnostics(
        args.output_dir / "diagnostics", every=diagnostics_every, resumed=bool(checkpoint)
    ) if use_diagnostics else None
    callbacks = [audit, diagnostics] if diagnostics is not None else [audit]
    train(**config, callbacks=callbacks, diagnostics=diagnostics, trainer_checkpoint=checkpoint)

    summary = audit.result
    summary["status"] = (
        "completed" if summary["steps_completed"] == summary["steps_planned"] else "incomplete"
    )
    summary["wall_seconds"] = time.monotonic() - start
    summary["mode"] = args.mode
    summary["diagnostics_seconds"] = diagnostics.seconds if diagnostics else 0.0
    summary["resume_step"] = resume_step
    if args.mode == "full" and summary["steps_planned"] != FULL_RUN_STEPS:
        raise RuntimeError(f"Unexpected step count: {summary['steps_planned']:,}")
    if args.mode == "timing" and summary["status"] == "completed":
        summary["estimated_full_training_hours"] = round(
            summary["training_seconds"] / summary["steps_completed"] * FULL_RUN_STEPS / 3600, 2
        )

    adapter_config = args.output_dir / "adapter_config.json"
    weights = next(
        (path for path in args.output_dir.glob("adapter_model.*") if path.suffix in {".safetensors", ".bin"}),
        None,
    )
    if weights is None or not adapter_config.is_file():
        raise RuntimeError("Training did not produce the expected StelLA adapter files.")
    saved_config = json.loads(adapter_config.read_text(encoding="utf-8"))
    if saved_config.get("peft_type") != "STELLA" or saved_config.get("stella_diag_s") is not False:
        raise RuntimeError("The saved adapter does not match the requested StelLA configuration.")

    summary["adapter_sha256"] = sha256(weights)
    summary_path = args.output_dir / "run_summary.json"
    write_json(summary_path, summary)
    if args.mode == "full" and summary["status"] == "completed":
        bundle = args.output_dir / "stella_adapter_for_colab.zip"
        with ZipFile(bundle, "w") as archive:
            for path in (adapter_config, weights, args.output_dir / "run_config.json", summary_path):
                archive.write(path, path.name)
        print(f"Colab adapter package: {bundle}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=RUN_PROFILES, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--temp-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--diagnostics-every", type=int, default=250)
    parser.add_argument("--resume-run", type=Path)
    run(parser.parse_args())
