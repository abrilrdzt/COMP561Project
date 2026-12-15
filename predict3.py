"""12-state biological HMM with baseline-estimated noise and Viterbi decoding."""
from pathlib import Path
import time
import numpy as np
import pandas as pd
from generate_data import STATES as BIO_STATES, CONDUCTANCE_PS, transition_probs

STATES = np.array(BIO_STATES)
GROUPS = np.array(list('ROD'))
K = len(STATES)
KEY = ['sweep_id', 'time_us']
FILES = (1, 2, 3)
OUT = Path('hmm_results_baseline_noise')
DT_US = 20
GLU_ON_M = 0.01
MEANS = np.array([CONDUCTANCE_PS.get(s, 0.0) * (-60.0) * 1e-3 for s in STATES])


def biological_transition():
    # Exact kinetic rates from the simulator. No training or parameter updates.
    return np.stack([transition_probs(g, DT_US * 1e-6) for g in (0.0, GLU_ON_M)])


def read_sweeps(i):
    # Never read ground truth or noise-free current during prediction.
    cols = KEY + ['noisy_current_pA', 'glutamate_on']
    df = pd.read_csv(f'dataset_{i}.csv', usecols=cols).sort_values(KEY)
    if df.empty or df.duplicated(KEY).any() or not np.isfinite(df.to_numpy()).all():
        raise ValueError(f'Invalid or duplicate samples in dataset {i}')
    sizes = df.groupby('sweep_id', sort=False).size()
    if sizes.nunique() != 1 or sizes.iloc[0] < 2:
        raise ValueError('Expected equal sweep lengths of at least two samples')
    shape = (len(sizes), sizes.iloc[0])
    if not (np.diff(df.time_us.to_numpy().reshape(shape), axis=1) == DT_US).all():
        raise ValueError('Expected sampling interval of 20 microseconds')
    flags = df.glutamate_on.to_numpy().reshape(shape)
    if not np.isin(flags, [0, 1]).all() or not (flags == flags[0]).all():
        raise ValueError('Expected a common binary pulse schedule')
    current = df.noisy_current_pA.to_numpy(float).reshape(shape).T.copy()
    return df[KEY].copy(), current, flags[0].astype(int)


def estimate_noise(current, phase):
    """Estimate Gaussian noise using only samples before the first pulse."""
    pulse = np.flatnonzero(phase == 1)
    if pulse.size == 0 or pulse[0] == 0:
        raise ValueError('Expected a nonempty pre-pulse baseline followed by glutamate')
    baseline = current[:pulse[0], :]
    if baseline.size < 2:
        raise ValueError('Need at least two baseline observations')
    sigma = float(baseline.std(ddof=0))
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError('Baseline noise estimate must be positive and finite')
    return sigma, float(baseline.mean()), int(baseline.size)


def log_emissions(x, sigma):
    return -.5*((x[..., None]-MEANS)/sigma)**2 - np.log(sigma*np.sqrt(2*np.pi))


def viterbi(x, phase, A, sigma):
    # Same decoder and R0 initial state as the prior BW comparison.
    T, n = x.shape
    with np.errstate(divide='ignore'):
        logA = np.log(A)
    score = np.full((n, K), -np.inf)
    score[:, 0] = 0
    back = np.zeros((T, n, K), dtype=np.int8)
    for t in range(1, T):
        candidates = score[:, :, None] + logA[phase[t]]
        back[t] = candidates.argmax(axis=1)
        score = candidates.max(axis=1) + log_emissions(x[t], sigma)
    path = np.empty((T, n), dtype=np.int8)
    path[-1] = score.argmax(axis=1)
    for t in range(T-1, 0, -1):
        path[t-1] = back[t, np.arange(n), path[t]]
    return STATES[path.T].ravel()


def main():
    OUT.mkdir(exist_ok=True)
    A = biological_transition()
    noise_summary = []
    print('Fixed biological rates; baseline-estimated noise; Viterbi only.', flush=True)
    for i in FILES:
        keys, current, phase = read_sweeps(i)
        sigma, baseline_mean, baseline_samples = estimate_noise(current, phase)
        print(f'Dataset {i}: baseline sigma = {sigma:.6f} pA, '
              f'mean = {baseline_mean:.6f} pA ({baseline_samples:,} samples)', flush=True)
        noise_summary.append({'dataset': i, 'sigma_pA': sigma,
                              'baseline_mean_pA': baseline_mean,
                              'baseline_samples': baseline_samples})
        np.savez(OUT/f'dataset_{i}_model.npz', transition=A, states=STATES,
                 means=MEANS, sigma=sigma, dt_us=DT_US, glu_on_M=GLU_ON_M,
                 initial=np.eye(K)[0])
        result = keys.copy()

        start = time.perf_counter()
        result['prediction'] = viterbi(current, phase, A, sigma)
        elapsed = time.perf_counter() - start
        print(f'Dataset {i}: Viterbi runtime = {elapsed:.4f} seconds', flush=True)

        filename = OUT/f'dataset_{i}_predictions.csv'
        result.to_csv(filename, index=False)
        print(f'Saved {filename}', flush=True)
    pd.DataFrame(noise_summary).to_csv(OUT/'noise_estimates.csv', index=False)


if __name__ == '__main__':
    main()