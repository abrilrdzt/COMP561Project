"""fast_dt.py -- how much of the model's error comes from our 20 microsecond readings?

Idea: simulate the receptor with very fast readings (0.5 microseconds), so almost no jump is
missed. Then keep only every k-th reading to get slower recordings (0.5, 1, 2, 5, 10 and 20 microseconds)
of the SAME receptor paths. Decode each one with the HMM that knows the true rules (it estimates the noise from the readings before the puff), and compare.
Because every recording comes from the same paths, differences are caused only by the reading speed.

"""
import numpy as np
import pandas as pd
from generate_data import generate, transition_probs, STATES, CONDUCTANCE_PS

# ---------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------
FINE_US = 0.5                         # reading interval of the simulation (microseconds)
DT_US = [20, 10, 5, 2, 1, 0.5]       # reading intervals to compare (must be multiples of FINE_US)
N_SWEEPS = 200                        # sweeps to simulate (400 is the real data; 200 is enough here and faster)
BASE_NOISE = 0.22                     # real noise (pA RMS) at 20 microseconds
GLU_M = 0.01                          # glutamate concentration during the puff (10 mM)
SEED = 7
OUT_CSV = "fast_dt_results.csv"

MEANS = np.array([CONDUCTANCE_PS.get(s, 0.0) * (-60.0) * 1e-3 for s in STATES])   # current of each state (pA)
GROUP = np.array([s[0] for s in STATES])                                        # 'R', 'O' or 'D' for each state

# ---------------------------------------------------------------
# 1. Simulate the true paths at the fastest reading speed
# ---------------------------------------------------------------
print(f"Simulating {N_SWEEPS} sweeps at {FINE_US} microseconds ...", flush=True)
sim = generate(n_sweeps=N_SWEEPS, dt=FINE_US * 1e-6, glu_M=GLU_M, seed=SEED)
n_per_sweep = len(sim["states"]) // N_SWEEPS
fine_states = sim["states"].reshape(N_SWEEPS, n_per_sweep)             # rows = sweeps, columns = time
fine_time_us = np.arange(n_per_sweep) * FINE_US
glutamate_fine = ((fine_time_us >= 5000) & (fine_time_us < 6000)).astype(int)   # puff is 5 to 6 ms


def decode(x, glu, A, sigma):
    """Viterbi: the single most likely path of hidden states. x has shape (sweeps, time)."""
    n, T = x.shape
    logA = np.log(np.maximum(A, 1e-300))                 # A[g] = transition matrix when glutamate is off (0) / on (1)
    score = np.full((n, 12), -np.inf)
    score[:, 0] = 0                                       # every sweep starts in R0
    back = np.zeros((T, n, 12), dtype=np.int8)
    const = -np.log(sigma * np.sqrt(2 * np.pi))
    for t in range(1, T):
        cand = score[:, :, None] + logA[glu[t]]           # all ways to get to each state
        back[t] = cand.argmax(axis=1)
        score = cand.max(axis=1) + (-0.5 * ((x[:, t, None] - MEANS) / sigma) ** 2 + const)
    path = np.empty((n, T), dtype=np.int8)
    path[:, -1] = score.argmax(axis=1)
    for t in range(T - 1, 0, -1):
        path[:, t - 1] = back[t, np.arange(n), path[:, t]]
    return path


rows = []
rng = np.random.default_rng(SEED + 1)
for noise_mode in ("same information", "same noise per reading"):
    for dt in DT_US:
        k = int(round(dt / FINE_US))                      # keep every k-th reading
        truth = fine_states[:, ::k]
        glu = glutamate_fine[::k]
        # noise per reading:
        #   "same information": faster readings get more noise each (sigma * sqrt(20 / dt)), so the
        #       information per millisecond stays equal to the real 20 us recording. Fair test.
        #   "same noise per reading": every reading has 0.22 pA, so faster = more information. Unrealistic.
        sigma = BASE_NOISE * np.sqrt(20 / dt) if noise_mode == "same information" else BASE_NOISE
        x = MEANS[truth] + rng.normal(0.0, sigma, size=truth.shape)
        A = np.stack([transition_probs(g, dt * 1e-6) for g in (0.0, GLU_M)])
        # the decoder estimates sigma from the
        # readings before the glutamate puff, when the receptor is resting and only noise is left
        first_puff = np.flatnonzero(glu == 1)[0]
        sigma_hat = x[:, :first_puff].std()
        pred = decode(x, glu, A, sigma_hat)

        correct = pred == truth
        group_correct = GROUP[pred] == GROUP[truth]
        row = dict(noise_mode=noise_mode, dt_us=dt, sigma_pA=round(sigma, 3), sigma_estimated_pA=round(sigma_hat, 3),
                   accuracy_12=correct.mean() * 100, accuracy_3=group_correct.mean() * 100)
        for name in STATES:                                           # recall of every state
            mask = truth == STATES.index(name)
            row[f"recall_{name}"] = correct[mask].mean() * 100
        rows.append(row)
        print(f"{noise_mode:24s} dt={dt:>4} us  sigma={sigma:.2f} (estimated {sigma_hat:.3f})  12-state {row['accuracy_12']:.2f}%  "
              f"3-group {row['accuracy_3']:.2f}%", flush=True)

table = pd.DataFrame(rows).round(2)
table.to_csv(OUT_CSV, index=False)
print("\nSaved", OUT_CSV)
print(table.to_string(index=False))