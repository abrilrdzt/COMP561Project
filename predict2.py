#attempting to predict more accurately state changes

"""Run python3 predict.py in the directory containing dataset_1.csv through dataset_3.csv."""
from pathlib import Path
import numpy as np
import pandas as pd

STATES = np.array("R0 R1 R2 R3 R4 O2 O3 O4 D1 D2 D3 D4".split())
MEANS = np.array([0, 0, 0, 0, 0, -0.54, -0.90, -1.26, 0, 0, 0, 0])
SIGMA = 0.22
K = len(STATES)
KEY = ["sweep_id", "time_us"]
OUT = Path("hmm_results")


def read_data(number, columns):
    df = pd.read_csv(f"dataset_{number}.csv", usecols=KEY + columns)
    if df.empty or df.isna().any().any() or df.duplicated(KEY).any():
        raise ValueError(f"Check dataset {number} for missing data or duplicate samples.")
    if "state_name" in columns and not df.state_name.isin(STATES).all():
        raise ValueError("Unknown state_name. Expected R0-R4, O2-O4 or D1-D4.")
    if "glutamate_on" in columns and not df.glutamate_on.isin([0, 1]).all():
        raise ValueError("glutamate_on must be 0 or 1.")
    return df.sort_values(KEY).reset_index(drop=True)


def train(df):
    # Count transitions in the labelled training sweeps only.
    states = pd.Categorical(df.state_name, categories=STATES).codes
    phase = df.glutamate_on.to_numpy(int)
    counts = np.zeros((2, K, K))
    same = df.sweep_id.to_numpy()[1:] == df.sweep_id.to_numpy()[:-1]
    np.add.at(counts, (phase[1:][same], states[:-1][same], states[1:][same]), 1)

    # For an unseen source state in a phase, default to staying in that state.
    missing = counts.sum(axis=2) == 0
    counts[missing] = np.eye(K)[np.where(missing)[1]]
    counts += 1e-8  # Avoid log(0) for transitions absent from training.
    return counts / counts.sum(axis=2, keepdims=True)


def viterbi(current, phase, trans):
    # Each sweep has its own DP table. Process all sweeps at the same time.
    n, T = current.shape
    log_trans = np.log(trans)
    back = np.zeros((n, T, K), dtype=np.int8)
    score = np.full((n, K), -np.inf)
    score[:, 0] = 0  # Assume R0 at the start. Its first emission is common to all paths.

    for t in range(1, T):
        # Rows are previous states and columns are destination states.
        candidates = score[:, :, None] + log_trans[phase[:, t]]
        back[:, t] = candidates.argmax(axis=1)
        # Gaussian log density without the constant shared by every state.
        emission = -0.5 * ((current[:, t, None] - MEANS) / SIGMA) ** 2
        score = candidates.max(axis=1) + emission

    # Trace back from the best final state.
    path = np.empty((n, T), dtype=np.int8)
    path[:, -1] = score.argmax(axis=1)
    for t in range(T - 1, 0, -1):
        path[:, t - 1] = back[np.arange(n), t, path[:, t]]
    return STATES[path]


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    trans = train(read_data(1, ["state_name", "glutamate_on"]))
    np.save(OUT / "transitions.npy", trans)

    for number in (2, 3):
        df = read_data(number, ["noisy_current_pA", "glutamate_on"])
        sizes = df.groupby("sweep_id").size()
        if sizes.nunique() != 1:
            raise ValueError("All sweeps in a dataset must have the same length.")
        shape = (len(sizes), sizes.iloc[0])
        current = df.noisy_current_pA.to_numpy(float).reshape(shape)
        phase = df.glutamate_on.to_numpy(int).reshape(shape)
        if not np.isfinite(current).all():
            raise ValueError("Invalid current measurement.")
        result = df[KEY].copy()
        result["prediction"] = viterbi(current, phase, trans).ravel()
        filename = OUT / f"dataset_{number}_predictions.csv"
        result.to_csv(filename, index=False)
        print("Saved", filename)