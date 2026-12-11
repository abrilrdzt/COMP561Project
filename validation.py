"""Run python3 validation.py after predict.py."""
import pandas as pd
from predict2 import KEY, OUT, STATES, read_data


def evaluate(truth, prediction, labels, name):
    cm = pd.crosstab(truth, prediction).reindex(index=labels, columns=labels, fill_value=0)
    cm.to_csv(OUT / f"{name}_confusion.csv")
    accuracy = (truth == prediction).mean()
    print(f"{name} accuracy = {accuracy:.2%}")
    return cm


if __name__ == "__main__":
    for number in (2, 3):
        name = f"dataset_{number}"
        truth = read_data(number, ["state_name"])
        pred = pd.read_csv(OUT / f"{name}_predictions.csv")
        df = truth.merge(pred, on=KEY, how="outer", validate="one_to_one")
        if df.state_name.isna().any() or not df.prediction.isin(STATES).all():
            raise ValueError("Check for missing, extra or invalid predictions.")

        evaluate(df.state_name, df.prediction, STATES, name + "_12")
        # First letter converts R0-R4 to R, O2-O4 to O and D1-D4 to D.
        cm = evaluate(df.state_name.str[0], df.prediction.str[0], list("ROD"), name + "_3")
        print(cm)
        for state in "ROD":
            total = cm.loc[state].sum()
            if total:
                print(f"{state} recall = {cm.loc[state, state] / total:.2%}")
        print()
