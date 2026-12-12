"""
Make 3 synthetic AMPA datasets (different random seeds), add Gaussian noise, save as CSV.
Output: dataset_1.csv, dataset_2.csv, dataset_3.csv  (one row per 20-microsecond reading)

Columns
  sweep_id          which sweep (0-399)
  time_us           microseconds since the start of the sweep
  glutamate_on      1 while the glutamate puff is on (5000-5980 us), else 0
  state_name        TRUE hidden state (R0..R4, O2..O4, D1..D4)    <- answer key, HMM must not see it
  state_index       same, as a number 0-11                         <- answer key
  group             TRUE group: R0, R1-R4, O2, O3, O4, D1-D4       <- answer key for grouped scoring
  current_pA        clean current (no noise)                       <- answer key
  noisy_current_pA  clean current + Gaussian noise                 <- this is what the HMM gets
"""
import numpy as np
import pandas as pd
import generate_data as S

NOISE_RMS_PA = 0.22          # Dawe et al. 2013 baseline noise (pA)
SEEDS = [1, 2, 3]            # one seed per dataset
DT_S = 20e-6                 # 20 microseconds between readings

GROUP_OF = {"R0": "R0", "R1": "R1-R4", "R2": "R1-R4", "R3": "R1-R4", "R4": "R1-R4",
            "O2": "O2", "O3": "O3", "O4": "O4",
            "D1": "D1-D4", "D2": "D1-D4", "D3": "D1-D4", "D4": "D1-D4"}


def make_dataset(seed, n_sweeps=400):
    d = S.generate(n_sweeps=n_sweeps, seed=seed)          # states + clean current
    clean = d["current_pA"]

    rng = np.random.default_rng(seed + 1000)              # separate dice for the noise
    noisy = clean + rng.normal(0.0, NOISE_RMS_PA, size=clean.size)

    # which reading number within the sweep (0, 1, 2, ...) -> time in microseconds
    step = np.rint(d["time_s"] / DT_S).astype(int)
    glutamate_on = ((step >= 250) & (step < 300)).astype(int)   # 5 ms of no glutamate, then 1 ms puff

    names = [S.STATES[i] for i in d["states"]]
    return pd.DataFrame({
        "sweep_id": d["sweep_id"],
        "time_us": step * 20,
        "glutamate_on": glutamate_on,
        "state_name": names,
        "state_index": d["states"],
        "group": [GROUP_OF[n] for n in names],
        "current_pA": clean.round(3) + 0.0,
        "noisy_current_pA": noisy.round(3),
    })


if __name__ == "__main__":
    for i, seed in enumerate(SEEDS, start=1):
        df = make_dataset(seed)
        df.to_csv(f"dataset_{i}.csv", index=False)
        extra = df["noisy_current_pA"] - df["current_pA"]
        print(f"dataset_{i}.csv: {len(df)} rows, noise std = {extra.std():.3f} pA")
        