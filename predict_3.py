"""12-state biological HMM with baseline-estimated noise and Viterbi decoding."""
from pathlib import Path
import numpy as np
import pandas as pd
from generate_data import STATES as BIO_STATES, CONDUCTANCE_PS, transition_probs

STATES = np.array(BIO_STATES)
GROUPS = np.array(list('ROD'))
K = len(STATES)
KEY = ['sweep_id', 'time_us']
FILES = (1, 2, 3)
OUT = Path('hmm_results_baseline_noise')
# Time interval in microseconds
DT_US = 20
# Molar concentration of glutamate during pulse (10 mM)
GLU_ON_M = 0.01
# Holding voltage across the cell membrane (mV)
V_HOLD_MV = -60.0
# Expected current for each state (non-zero for O2, O3, O4 and zero for all other states)
MEANS = np.array([CONDUCTANCE_PS.get(s, 0.0) * V_HOLD_MV * 1e-3 for s in STATES])

# The transition probability matrices corresponding to glutamate being absent vs present
A_off = transition_probs(0.0, DT_US * 1e-6)
A_on = transition_probs(GLU_ON_M, DT_US * 1e-6)
transition_matrices = np.stack([A_off, A_on])


def read_sweeps(i):
    # Never read ground truth or noise-free current during prediction.
    cols = KEY + ['noisy_current_pA', 'glutamate_on']
    df = pd.read_csv(f'dataset_{i}.csv', usecols=cols).sort_values(KEY)

    # Ensure data is valid
    if df.empty or df.duplicated(KEY).any() or not np.isfinite(df.to_numpy()).all():
        raise ValueError(f'Invalid or duplicate samples in dataset {i}')

    # Count observations in each sweep and ensure all sweeps have equal lengths
    sizes = df.groupby('sweep_id', sort=False).size()
    if sizes.nunique() != 1 or sizes.iloc[0] < 2:
        raise ValueError('Expected equal sweep lengths of at least two samples')

    # (num of sweeps, num of observations/sweep)
    shape = (len(sizes), sizes.iloc[0])

    # Ensure all observations within each sweep are 20 microseconds apart
    if not (np.diff(df.time_us.to_numpy().reshape(shape), axis=1) == DT_US).all():
        raise ValueError('Expected sampling interval of 20 microseconds')

    # Ensure glutamate flags are binary and all sweeps have the same pulse schedule
    flags = df.glutamate_on.to_numpy().reshape(shape)
    if not np.isin(flags, [0, 1]).all() or not (flags == flags[0]).all():
        raise ValueError('Expected a common binary pulse schedule')

    # Organize noisy current readings into a matrix
    # Rows correspond to time steps and columns correspond to sweeps
    current = df.noisy_current_pA.to_numpy(float).reshape(shape).T.copy()

    return df[KEY].copy(), current, flags[0].astype(int)


def estimate_noise(current, phase):
    """Estimate Gaussian noise using only samples before the first pulse."""
    pulse = np.flatnonzero(phase == 1)

    # Makes sure there are pre-pulse readings to estimate the noise from
    if pulse.size == 0 or pulse[0] == 0:
        raise ValueError('Expected a nonempty pre-pulse baseline followed by glutamate')

    # Get the pre-pulse current observations
    baseline = current[:pulse[0], :]

    if baseline.size < 2:
        raise ValueError('Need at least two baseline observations')

    # Calculates the standard deviation in current across all pre-pulse observations
    sigma = float(baseline.std(ddof=0))

    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError('Baseline noise estimate must be positive and finite')

    # Return estimated noise standard deviation, average observed baseline current, and number of pre-pulse observations
    return sigma, float(baseline.mean()), int(baseline.size)


def log_emissions(x, sigma):
    # Calculate the log-Gaussian emission likelihood of each
    # observed current under each possible hidden state
    return -.5*((x[..., None]-MEANS)/sigma)**2 - np.log(sigma*np.sqrt(2*np.pi))


def viterbi(x, phase, A, sigma):
    # Num observations/sweep and number of sweeps
    T, n = x.shape
    # Convert transition probabilities into log probabilities
    with np.errstate(divide='ignore'):
        logA = np.log(A)

    # Initialize the score matrix, assuming all sweeps start in R0
    score = np.full((n, K), -np.inf)
    score[:, 0] = 0

    # Initialize the traceback matrix
    traceback = np.zeros((T, n, K), dtype=np.int8)

    for t in range(1, T):
        # Calculate candidate path scores for all possible transitions
        candidates = score[:, :, None] + logA[phase[t]]
        # Store the best predecessor state for each destination state
        traceback[t] = candidates.argmax(axis=1)
        # Update the best path scores by incorporating log emission likelihoods
        score = candidates.max(axis=1) + log_emissions(x[t], sigma)

    # Reconstruct the optimal path of states for each sweep using the traceback matrix
    path = np.empty((T, n), dtype=np.int8)
    path[-1] = score.argmax(axis=1)
    for t in range(T-1, 0, -1):
        path[t-1] = traceback[t, np.arange(n), path[t]]

    # Convert state indices to state names and flatten the paths in sweep order
    return STATES[path.T].ravel()


def main():
    # Create the output directory
    OUT.mkdir(exist_ok=True)

    # Store noise statistics for each dataset
    noise_summary = []

    print('Fixed biological rates; baseline-estimated noise; Viterbi only.', flush=True)

    # Process each dataset independently
    for i in FILES:

        # Load and prepare the observations
        keys, current, phase = read_sweeps(i)

        # Estimate the noise standard deviation from the baseline currents
        sigma, baseline_mean, baseline_samples = estimate_noise(current, phase)

        print(f'Dataset {i}: baseline sigma = {sigma:.6f} pA, '
              f'mean = {baseline_mean:.6f} pA ({baseline_samples:,} samples)', flush=True)

        # Store the noise statistics for the current dataset
        noise_summary.append({
            'dataset': i,
            'sigma_pA': sigma,
            'baseline_mean_pA': baseline_mean,
            'baseline_samples': baseline_samples
        })

        # Predict the optimal state path for each sweep using Viterbi
        result = keys.copy()
        result['prediction'] = viterbi(current, phase, transition_matrices, sigma)

        # Save the predicted state sequences
        filename = OUT/f'dataset_{i}_predictions.csv'
        result.to_csv(filename, index=False)
        print(f'Saved {filename}', flush=True)

    # Save the noise statistics across all datasets
    pd.DataFrame(noise_summary).to_csv(OUT/'noise_estimates.csv', index=False)


if __name__ == '__main__':
    main()

