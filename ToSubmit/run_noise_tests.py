"""Run model.py on three datasets at four noise levels.

Run make_dataset.py and make_datasets2.py first. Use --resume only if
the data and model are unchanged.
"""
import argparse
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
KEY = ["sweep_id", "time_us"]
STATES = "R0 R1 R2 R3 R4 O2 O3 O4 D1 D2 D3 D4".split()
SOURCES = {i: ROOT / f"dataset_2{i}.csv" for i in (1, 2, 3)}
LEVELS = {"0.00": "current_pA", "0.22": "noisy_current_pA", "0.44": "noisy_current_0.44_pA",
          "0.66": "noisy_current_0.66_pA"}


def predict_clean(script, work):
    """Load a private copy of the predictor and use deterministic emissions only here."""
    spec = importlib.util.spec_from_file_location("_clean_hmm", script)
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)

    def exact_emissions(x, sigma):
        # All nine zero-current states remain equally compatible with a zero reading.
        matches = np.isclose(x[..., None], model.MEANS, atol=1e-8, rtol=0)
        if not matches.any(axis=-1).all():
            raise ValueError("Unexpected current_pA value for the noise-free model")
        return np.where(matches, 0.0, -np.inf)

    model.log_emissions = exact_emissions
    if hasattr(model, "biological_transition"):
        A = model.biological_transition()
    else:
        A = model.transition_matrices
    previous = Path.cwd()
    try:
        os.chdir(work)
        model.OUT.mkdir(exist_ok=True)
        rows = []
        for i in SOURCES:
            keys, current, phase = model.read_sweeps(i)
            if not np.allclose(current[0], model.MEANS[0], atol=1e-8, rtol=0):
                raise ValueError("Initial sample incompatible with R0")
            pred = model.viterbi(current, phase, A, 0.0)
            decoded = pd.Series(pred).map(dict(zip(model.STATES, model.MEANS)))
            if not np.allclose(decoded, current.T.ravel(), atol=1e-8, rtol=0):
                raise ValueError("No valid path matches the clean current")
            keys["prediction"] = pred
            keys.to_csv(model.OUT / f"dataset_{i}_predictions.csv", index=False)
            np.savez(model.OUT / f"dataset_{i}_model.npz", transition=A, states=model.STATES,
                     means=model.MEANS, sigma=0.0, emission="deterministic",
                     dt_us=model.DT_US, glu_on_M=model.GLU_ON_M, initial=np.eye(len(model.STATES))[0])
            baseline = current[:np.flatnonzero(phase)[0]]
            rows.append(dict(dataset=i, sigma_pA=0.0, baseline_mean_pA=baseline.mean(),
                             baseline_samples=baseline.size, sigma_source="known clean"))
        pd.DataFrame(rows).to_csv(model.OUT / "noise_estimates.csv", index=False)
    finally:
        os.chdir(previous)


def predict(script, folder, column):
    with TemporaryDirectory(dir=folder.parent) as temp:
        work = Path(temp)
        for i, path in SOURCES.items():
            data = pd.read_csv(path, usecols=KEY + ["glutamate_on", column])
            data.rename(columns={column: "noisy_current_pA"}).to_csv(
                work / f"dataset_{i}.csv", index=False)
        if column == "current_pA":
            predict_clean(script, work)
        else:
            subprocess.run([sys.executable, str(script)], cwd=work, check=True)
        # Locate the output by its contents so model.py can name its own folder.
        required = ["noise_estimates.csv"] + [f"dataset_{i}_predictions.csv" for i in SOURCES]
        matches = [p for p in work.iterdir() if p.is_dir()
                   and all((p / name).is_file() for name in required)]
        if len(matches) != 1:
            raise RuntimeError("Expected one results folder from model.py containing "
                               "noise_estimates.csv and all three prediction CSVs.")
        matches[0].rename(folder)


def evaluate(cm, folder, name):
    actual, predicted = cm.sum(axis=1), cm.sum(axis=0)
    correct = pd.Series(np.diag(cm), index=cm.index)
    metrics = pd.DataFrame({"Actual": actual, "Predicted": predicted, "Correct": correct,
                            "Recall": correct / actual, "Precision": correct / predicted,
                            "F1": 2 * correct / (actual + predicted)})
    cm.to_csv(folder / f"{name}_confusion.csv")
    metrics.to_csv(folder / f"{name}_metrics.csv")
    return correct.sum() / actual.sum()


def score(folder, level):
    rows, pooled = [], {}
    for i, path in SOURCES.items():
        truth = pd.read_csv(path, usecols=KEY + ["state_name"])
        pred = pd.read_csv(folder / f"dataset_{i}_predictions.csv")
        df = truth.merge(pred, on=KEY, how="outer", validate="one_to_one")
        if df.empty or not df.state_name.isin(STATES).all() or not df.prediction.isin(STATES).all():
            raise ValueError(f"Missing or invalid states or mismatched samples in {path.name}")
        row = dict(dataset=i, source=path.name, samples=len(df))
        for labels in (STATES, list("ROD")):
            k = len(labels)
            y, p = df.state_name, df.prediction
            if k == 3:
                y, p = y.str[0], p.str[0]
            cm = pd.crosstab(y, p).reindex(index=labels, columns=labels, fill_value=0)
            row[f"accuracy_{k}"] = evaluate(cm, folder, f"dataset_{i}_{k}")
            pooled[k] = pooled.get(k, 0) + cm
        rows.append(row)
    row = dict(dataset="pooled", source="pooled", samples=sum(r["samples"] for r in rows))
    for k, cm in pooled.items():
        row[f"accuracy_{k}"] = evaluate(cm, folder, f"pooled_{k}")
    rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(folder / "summary.csv", index=False)
    estimates = pd.read_csv(folder / "noise_estimates.csv")
    summary["dataset"] = summary.dataset.astype(str)
    estimates["dataset"] = estimates.dataset.astype(str)
    summary = summary.merge(estimates, on="dataset", how="left", validate="one_to_one")
    summary["nominal_sigma_pA"] = level
    return summary.rename(columns={"sigma_pA": "estimated_sigma_pA", "dataset": "temporary_id"})


def compare(folder):
    folder = Path(folder)
    table = pd.DataFrame(index=STATES)
    actual = None
    for level in LEVELS:
        path = folder / f"sigma_{level}" / "pooled_12_metrics.csv"
        metrics = pd.read_csv(path, index_col=0).loc[STATES]
        if actual is not None and not metrics["Actual"].equals(actual):
            raise ValueError(f"True state counts differ in {path}")
        actual = metrics["Actual"]
        table[f"σ = {level}"] = metrics["Recall"] * 100

    change = table["σ = 0.66"] - table["σ = 0.22"]
    display = table.apply(lambda col: col.map(lambda v: f"{v:.2f}%" if pd.notna(v) else "N/A"))
    display["Change (1× → 3×)"] = change.map(
        lambda v: f"{v:+.2f} pp" if pd.notna(v) else "N/A")
    for level in ("0.22", "0.44", "0.66"):
        diff = table[f"σ = {level}"] - table["σ = 0.00"]
        display[f"Δ {level} vs clean"] = diff.map(
            lambda v: f"{v:+.2f} pp" if pd.notna(v) else "N/A")
    display.index.name = "State"
    print("\nPooled recall by state\n")
    print(display.reset_index().to_string(index=False))
    output = folder / "state_recall.csv"
    display.to_csv(output, encoding="utf-8-sig")
    print(f"\nSaved {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, help="Previous noise_tests folder for unchanged inputs")
    args = parser.parse_args()
    script = ROOT / "model.py"
    if not script.is_file():
        raise FileNotFoundError(f"Place model.py beside this runner in {ROOT}")
    for path in SOURCES.values():
        missing = set(KEY + ["state_name", "glutamate_on", *LEVELS.values()]) - set(pd.read_csv(path, nrows=0))
        if missing:
            raise ValueError(f"{path.name} missing {missing}. Run make_datasets2.py first.")
    output = Path(mkdtemp(prefix="noise_tests_", dir=ROOT))
    print(f"Results in {output}", flush=True)
    summaries = []
    for level, column in LEVELS.items():
        folder = output / f"sigma_{level}"
        old = args.resume / folder.name if args.resume else None
        required = ["noise_estimates.csv"] + [f"dataset_{i}_predictions.csv" for i in SOURCES]
        if level != "0.00" and old and all((old / name).is_file() for name in required):
            print(f"Reusing predictions from {old}", flush=True)
            folder.mkdir()
            for name in required:
                shutil.copy2(old / name, folder / name)
            for model in old.glob("dataset_*_model.npz"):
                shutil.copy2(model, folder / model.name)
        else:
            print(f"Predicting {column} with {script.name}", flush=True)
            predict(script, folder, column)
        summary = score(folder, level)
        print(summary[["source", "accuracy_12", "accuracy_3"]].to_string(index=False), flush=True)
        summaries.append(summary)
        pd.concat(summaries, ignore_index=True).to_csv(output / "comparison.csv", index=False)
    print(f"Saved {output / 'comparison.csv'}")
    print("\nPooled accuracy by noise level")
    pooled = pd.concat(summaries, ignore_index=True)
    print(pooled.loc[pooled.source == "pooled", ["nominal_sigma_pA", "accuracy_12", "accuracy_3"]]
          .to_string(index=False, float_format="{:.2%}".format))
    compare(output)


if __name__ == "__main__":
    main()

