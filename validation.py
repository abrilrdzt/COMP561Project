"""Run python3 validation12.py from COMP561Project after validation.py."""
from pathlib import Path
import pandas as pd

STATES = "R0 R1 R2 R3 R4 O2 O3 O4 D1 D2 D3 D4".split()
OUT = Path("hmm_results")


def evaluate(number):
    # Rows are the true states and columns are the predicted states.
    filename = OUT / f"dataset_{number}_12_confusion.csv"
    cm = pd.read_csv(filename, index_col=0).loc[STATES, STATES]
    if cm.isna().any().any() or (cm < 0).any().any() or cm.to_numpy().sum() == 0:
        raise ValueError(f"Check the counts in {filename}")

    results = []
    for state in STATES:
        actual = cm.loc[state].sum()
        predicted = cm[state].sum()
        correct = cm.loc[state, state]

        # Leave undefined metrics blank in the CSV and show N/A in the terminal.
        recall = correct / actual if actual else float("nan")
        precision = correct / predicted if predicted else float("nan")
        f1 = 2 * correct / (actual + predicted) if actual + predicted else float("nan")
        results.append([state, actual, predicted, correct, recall, precision, f1])

    table = pd.DataFrame(results, columns=[
        "State", "Actual", "Predicted", "Correct", "Recall", "Precision", "F1"
    ])
    accuracy = table.Correct.sum() / table.Actual.sum()
    print(f"\nDataset {number} | 12-state accuracy = {accuracy:.2%}")
    print(table.to_string(index=False, float_format="{:.2%}".format, na_rep="N/A"))
    # CSV metrics are fractions between 0 and 1.
    table.to_csv(OUT / f"dataset_{number}_12_metrics.csv", index=False)


if __name__ == "__main__":
    for number in (2, 3):
        evaluate(number)