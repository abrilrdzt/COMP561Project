"""Fit and decode a three-state AMPA HMM from the project CSVs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


STATE_NAMES = np.array(["R", "O", "D"])  # resting, open, desensitized
RESTING, OPEN = 0, 1
OPEN_LEVELS_PA = np.array([-0.54, -0.90, -1.26])
NOISE_STD_PA = 0.22


def log_emissions(current, open_weights):
    """Return log current densities and the three open mixture terms."""
    # R and D both have a mean of 0 pA. For O, sum over its three sublevels.
    log_normalizer = np.log(NOISE_STD_PA * np.sqrt(2 * np.pi))
    closed = -0.5 * (current / NOISE_STD_PA) ** 2 - log_normalizer
    open_distances = (current[..., None] - OPEN_LEVELS_PA) / NOISE_STD_PA
    with np.errstate(divide="ignore"):
        open_terms = np.log(open_weights) - 0.5 * open_distances**2 - log_normalizer
    opened = np.logaddexp.reduce(open_terms, axis=-1)
    return np.stack([closed, opened, closed], axis=-1), open_terms


def viterbi(current, transition, *, glutamate_on=None, open_weights=None):
    """Return R/O/D indices for one sweep or a batch of equal-length sweeps."""
    current = np.asarray(current, dtype=float)
    one_sweep = current.ndim == 1
    current = np.atleast_2d(current)
    num_sweeps, num_samples = current.shape
    path = np.empty((num_sweeps, num_samples), dtype=np.int8)
    if num_samples == 0:
        return path[0] if one_sweep else path

    transition = np.asarray(transition, dtype=float)
    if transition.shape == (3, 3):
        transition = transition[None, :, :]
        glutamate_on = np.zeros(num_samples, dtype=int)
    elif transition.shape == (2, 3, 3):
        glutamate_on = np.asarray(glutamate_on)
        if glutamate_on.shape != (num_samples,) or not np.isin(glutamate_on, [0, 1]).all():
            raise ValueError("Supply one glutamate_on flag (0 or 1) per sample.")
        glutamate_on = glutamate_on.astype(int)
    else:
        raise ValueError("Expected one 3x3 matrix or two 3x3 matrices (off, on).")

    if open_weights is None:
        open_weights = np.full(3, 1 / 3)
    log_current, _ = log_emissions(current, open_weights)
    with np.errstate(divide="ignore"):
        log_transition = np.log(transition)  # A zero transition gives -inf.

    # Within each sweep, rows are samples and columns are ending states.
    best_score = np.full((num_sweeps, num_samples, 3), -np.inf)
    previous_state = np.zeros_like(best_score, dtype=np.int8)
    best_score[:, 0, RESTING] = log_current[:, 0, RESTING]

    for sample in range(1, num_samples):
        # Use the glutamate flag at the sample we are moving into.
        step_transition = log_transition[glutamate_on[sample]]
        for next_state in range(3):
            scores = best_score[:, sample - 1] + step_transition[:, next_state]
            previous_state[:, sample, next_state] = scores.argmax(axis=1)
            best_score[:, sample, next_state] = (
                scores.max(axis=1) + log_current[:, sample, next_state]
            )

    # Start at the best final state and follow the stored predecessors.
    sweep_indices = np.arange(num_sweeps)
    path[:, -1] = best_score[:, -1].argmax(axis=1)
    for sample in range(num_samples - 1, 0, -1):
        path[:, sample - 1] = previous_state[sweep_indices, sample, path[:, sample]]
    return path[0] if one_sweep else path


def fit_model(current, glutamate_on, max_iterations):
    """Learn off/on transitions and open-level weights from noisy currents."""
    # These are starting guesses. Rows are previous states, columns are next states.
    transition = np.array([
        [[0.9998, 0.0001, 0.0001], [0.04, 0.95, 0.01], [0.002, 0.0001, 0.9979]],
        [[0.94, 0.05, 0.01], [0.01, 0.97, 0.02], [0.001, 0.001, 0.998]],
    ])
    open_weights = np.full(3, 1 / 3)
    num_sweeps, num_samples = current.shape
    likelihood_history = []

    for iteration in range(max_iterations + 1):
        log_current, open_terms = log_emissions(current, open_weights)

        # A common offset per observation keeps the emission values in range.
        offsets = log_current.max(axis=-1, keepdims=True)
        emission = np.exp(log_current - offsets)

        # Forward pass. Save the scale at each sample for the backward pass.
        forward = np.zeros_like(emission)
        forward[:, 0, RESTING] = 1.0
        scales = np.ones_like(current)
        for sample in range(1, num_samples):
            step_transition = transition[glutamate_on[sample]]
            scores = (forward[:, sample - 1] @ step_transition) * emission[:, sample]
            scales[:, sample] = scores.sum(axis=1)
            forward[:, sample] = scores / scales[:, sample, None]

        likelihood = log_current[:, 0, RESTING].sum()
        likelihood += (np.log(scales[:, 1:]) + offsets[:, 1:, 0]).sum()
        likelihood_history.append(likelihood)
        if iteration == max_iterations:
            break
        if iteration > 0 and abs(likelihood - likelihood_history[-2]) / current.size < 1e-7:
            break

        # Backward pass. Count transitions and open sublevels using probabilities.
        backward = np.ones((num_sweeps, 3))
        transition_counts = np.zeros_like(transition)
        open_counts = npd.zeros(3)
        level_probabilities = np.exp(open_terms - log_current[..., OPEN, None])
        for sample in range(num_samples - 1, 0, -1):
            phase = glutamate_on[sample]
            step_transition = transition[phase]
            open_probability = forward[:, sample, OPEN] * backward[:, OPEN]
            open_counts += open_probability @ level_probabilities[:, sample]

            future = emission[:, sample] * backward / scales[:, sample, None]
            transition_counts[phase] += step_transition * (forward[:, sample - 1].T @ future)
            backward = future @ step_transition.T

        # Small pseudocounts keep every row defined even if a phase has no visits.
        transition_counts += 1e-8
        open_counts += 1e-8
        transition = transition_counts / transition_counts.sum(axis=-1, keepdims=True)
        open_weights = open_counts / open_counts.sum()

    return transition, open_weights, likelihood_history


def read_sweeps(filename):
    """Read the currents and pulse flags, ordered by sweep and time."""
    data = pd.read_csv(filename).sort_values(["sweep_id", "time_us"])
    if data.empty or data[["sweep_id", "time_us"]].isna().any().any():
        raise ValueError(f"{filename}: expected nonempty sweeps with IDs and times.")

    sweep_lengths = data.groupby("sweep_id", sort=False).size()
    if sweep_lengths.nunique() != 1:
        raise ValueError(f"{filename}: expected equal-length sweeps.")

    samples_per_sweep = sweep_lengths.iloc[0]
    current = data["noisy_current_pA"].to_numpy(dtype=float).reshape(-1, samples_per_sweep)
    pulse_flags = data["glutamate_on"].to_numpy().reshape(-1, samples_per_sweep)
    pulse_schedule = pulse_flags[0]

    if not np.isfinite(current).all():
        raise ValueError(f"{filename}: noisy_current_pA must contain finite values.")
    if not np.isin(pulse_schedule, [0, 1]).all() or not (pulse_flags == pulse_schedule).all():
        raise ValueError(f"{filename}: expected the same 0/1 pulse schedule in each sweep.")

    return data, current, pulse_schedule.astype(int)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv_files", nargs="+", help="Fit on the first CSV and decode every CSV."
    )
    parser.add_argument("--out", type=Path, default=Path("hmm_results"))
    parser.add_argument("--iterations", type=int, default=30)
    args = parser.parse_args()

    if args.iterations < 1:
        parser.error("--iterations must be positive.")
    args.out.mkdir(parents=True, exist_ok=True)

    for file_number, filename in enumerate(args.csv_files):
        data, current, glutamate_on = read_sweeps(filename)
        if file_number == 0:
            transition, open_weights, _ = fit_model(
                current, glutamate_on, args.iterations
            )

        path = viterbi(
            current, transition, glutamate_on=glutamate_on, open_weights=open_weights
        )
        data["prediction"] = STATE_NAMES[path].ravel()

        prefix = f"{file_number}_{Path(filename).stem}"
        data.sort_index().to_csv(args.out / f"{prefix}_decoded.csv", index=False)

        # Validation will run in validation.py.
        # if "state_name" not in data:
        #     continue
        # truth = data["state_name"].str[0]
        # if not truth.isin(STATE_NAMES).all():
        #     raise ValueError(f"{filename}: expected state names starting with R, O, or D.")
        # confusion = pd.crosstab(truth, data["prediction"])
        # confusion = confusion.reindex(index=STATE_NAMES, columns=STATE_NAMES, fill_value=0)
        # confusion.to_csv(args.out / f"{prefix}_confusion.csv")
        # split = "training" if file_number == 0 else "held out"
        # print(f"{filename} ({split})")
        # print(confusion)
        # print(f"Accuracy: {float(np.trace(confusion)) / current.size:.1%}")
        # print(f"Always-R baseline: {(truth == 'R').mean():.1%}")
if __name__ == "__main__":
    main()