# COMP 561  AMPA Receptor State Prediction

A 12-state hidden Markov model uses the Viterbi algorithm to infer receptor states from simulated current recordings.

## Files

| Script | Purpose |
| --- | --- |
| `generate_data.py` | Simulates receptor activity and current |
| `make_dataset.py` | Calls the simulator to create three datasets |
| `make_datasets2.py` | Adds noise levels of 0.44 and 0.66 pA |
| `model.py` | Predicts receptor states |
| `run_noise_tests.py` | Compares accuracy at 0, 0.22, 0.44 and 0.66 pA |

## Quick start

Run from the `ToSubmit` folder.

```bash
python3 -m pip install numpy pandas scipy
python3 make_dataset.py
python3 make_datasets2.py
python3 model.py
python3 run_noise_tests.py
```
