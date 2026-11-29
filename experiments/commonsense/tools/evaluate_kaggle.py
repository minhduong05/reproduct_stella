"""Run StelLA's commonsense evaluator with local, versioned Kaggle inputs."""

import argparse
import json
from pathlib import Path
from statistics import mean
import time
from types import SimpleNamespace

from evaluate_commonsense import BENCHMARKS, extract_answer, generate_responses, load_model
from train_kaggle import FULL_RUN_STEPS, inspect_gpu, inspect_model, sha256, write_json


def verified_run(run, model_dir, adapter_dir):
    summary = json.loads((run / "run_summary.json").read_text(encoding="utf-8"))
    config = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    if (config["mode"], summary["status"], summary["steps_completed"]) != ("full", "completed", FULL_RUN_STEPS):
        raise ValueError("Select the completed full run with 31,932 steps.")

    model = inspect_model(model_dir)
    for key in ("file_sha256", "weight_file_sizes"):
        if model[key] != config["model"][key]:
            raise ValueError(f"Base model differs from the training run ({key}).")
    weights = [file for file in adapter_dir.glob("adapter_model.*") if file.suffix in {".safetensors", ".bin"}]
    if len(weights) != 1 or sha256(weights[0]) != summary["adapter_sha256"]:
        raise ValueError("Adapter weights do not match the completed run.")
    adapter_config = adapter_dir / "adapter_config.json"
    adapter = json.loads(adapter_config.read_text(encoding="utf-8"))
    if adapter.get("peft_type") != "STELLA" or adapter.get("stella_diag_s") is not False:
        raise ValueError("Expected a StelLA adapter with dense S.")
    return {
        "base_model": {key: model[key] for key in ("file_sha256", "weight_file_sizes")},
        "adapter_sha256": summary["adapter_sha256"],
        "adapter_config_sha256": sha256(adapter_config),
        "best_checkpoint": summary["best_checkpoint"],
        "training_seed": config["train_arguments"]["seed"],
    }


def read_predictions(path, rows, options):
    if not path.is_file():
        return []
    predictions = []
    with path.open(encoding="utf-8") as file:
        for index, line in enumerate(file):
            # A power or kernel failure can interrupt the final line of a streamed file.
            if not line.endswith("\n"):
                break
            item = json.loads(line)
            if index >= len(rows) or item["index"] != index or item["answer"] != rows[index]["answer"]:
                raise ValueError(f"Prediction {index} in {path} does not match the test set.")
            prediction = extract_answer(options, item["output_pred"])
            if item["pred"] != prediction or item["flag"] != (prediction == item["answer"]):
                raise ValueError(f"Prediction {index} in {path} does not match the scoring rule.")
            predictions.append(item)
    return predictions


def write_summary(output, records, mode, source_run, started):
    complete = all(item["evaluated"] == item["planned"] for item in records.values())
    summary = {
        "status": "completed" if complete else "incomplete",
        "mode": mode,
        "source_run": source_run.name,
        "evaluated": sum(item["evaluated"] for item in records.values()),
        "planned": sum(item["planned"] for item in records.values()),
        "evaluation_wall_seconds": round(time.monotonic() - started, 2),
        "benchmarks": records,
        "macro_accuracy_percent": mean(item["accuracy_percent"] for item in records.values())
        if complete and mode == "full" else None,
    }
    temporary = output / "evaluation_summary.tmp"
    write_json(temporary, summary)
    temporary.replace(output / "evaluation_summary.json")
    return summary


def run(args):
    started = time.monotonic()
    gpu = inspect_gpu()
    data_info = json.loads((args.bundle / "stella_eval_manifest.json").read_text(encoding="utf-8"))
    if set(data_info["benchmarks"]) != set(BENCHMARKS):
        raise ValueError("The evaluation bundle must contain all eight commonsense benchmarks.")
    identity = verified_run(args.run, args.model_dir, args.adapter_dir)
    identity.update(mode=args.mode, tests=data_info["benchmarks"], evaluator=data_info["source_sha256"])
    if args.resume:
        previous = json.loads((args.resume / "eval_config.json").read_text(encoding="utf-8"))
        if previous["identity"] != identity:
            raise ValueError("Resume requires the same adapter, base model, test data and evaluation mode.")

    tests = {}
    records = {}
    for name in BENCHMARKS:
        item = data_info["benchmarks"][name]
        path = args.bundle / "dataset" / name / "test.json"
        if sha256(path) != item["sha256"]:
            raise ValueError(f"Test checksum mismatch: {name}")
        rows = json.loads(path.read_text(encoding="utf-8"))
        if len(rows) != item["rows"]:
            raise ValueError(f"Unexpected test size: {name}")
        tests[name] = rows[:2] if args.mode == "smoke" else rows
        records[name] = {"planned": len(tests[name]), "evaluated": 0, "correct": 0, "accuracy_percent": None}

    args.output.mkdir(parents=True, exist_ok=False)
    predictions = args.output / "predictions"
    predictions.mkdir()
    write_json(args.output / "eval_config.json", {
        "identity": identity,
        "source_run": str(args.run),
        "gpu": gpu,
        "generation": {"batch_size": 1, "num_beams": 4, "max_new_tokens": 32, "dtype": "bfloat16"},
    })

    cases = SimpleNamespace(model="LLaMA3-8B", base_model=str(args.model_dir), lora_weights=str(args.adapter_dir),
                            adapter="Stella", load_8bit=False)
    for name, rows in tests.items():
        cases.dataset = name
        target = predictions / f"{name}.jsonl"
        previous = read_predictions(args.resume / "predictions" / target.name, rows, cases) if args.resume else []
        with target.open("w", encoding="utf-8") as file:
            for item in previous:
                file.write(json.dumps(item, ensure_ascii=False) + "\n")
        record = records[name]
        record.update(evaluated=len(previous), correct=sum(item["flag"] for item in previous))
        if len(previous) == len(rows):
            record["accuracy_percent"] = 100 * record["correct"] / len(rows)

    summary = write_summary(args.output, records, args.mode, args.run, started)
    if summary["status"] == "completed" or time.time() >= args.deadline:
        return summary

    tokenizer, model = load_model(cases, local_files_only=True)
    model.eval()
    for name, rows in tests.items():
        cases.dataset = name
        record = records[name]
        if record["evaluated"] == len(rows):
            continue
        with (predictions / f"{name}.jsonl").open("a", encoding="utf-8", buffering=1) as file:
            for index in range(record["evaluated"], len(rows)):
                if time.time() >= args.deadline:
                    print("Evaluation time budget reached. Progress is saved.", flush=True)
                    return write_summary(args.output, records, args.mode, args.run, started)
                row = rows[index]
                response, = generate_responses(tokenizer, model, [row["instruction"]])
                pred = extract_answer(cases, response)
                correct = pred == row["answer"]
                item = {**row, "index": index, "output_pred": response, "pred": pred, "flag": correct}
                file.write(json.dumps(item, ensure_ascii=False) + "\n")
                record["evaluated"] += 1
                record["correct"] += correct
                if record["evaluated"] % 100 == 0 and record["evaluated"] < len(rows):
                    write_summary(args.output, records, args.mode, args.run, started)
                    print(f"{name}: {record['evaluated']}/{len(rows)}", flush=True)
        record["accuracy_percent"] = 100 * record["correct"] / len(rows)
        summary = write_summary(args.output, records, args.mode, args.run, started)
        print(f"{name}: {record['evaluated']}/{len(rows)}, accuracy {record['accuracy_percent']:.2f}%", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("bundle", "run", "model-dir", "adapter-dir", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=("smoke", "full"))
    parser.add_argument("--deadline", required=True, type=float)
    parser.add_argument("--resume", type=Path)
    print(json.dumps(run(parser.parse_args()), indent=2), flush=True)
