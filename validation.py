"""Score datasets 2 and 3 after running predict2.py."""
import numpy as np
import pandas as pd
from predict2 import KEY, OUT, STATES, TEST_FILES


def evaluate(cm, name):
    # Rows are true states. Columns are predictions. Undefined rates stay blank.
    actual = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    correct = pd.Series(np.diag(cm),index=cm.index)
    metrics = pd.DataFrame({"Actual":actual, "Predicted":predicted, "Correct":correct,
                            "Recall":correct/actual, "Precision":correct/predicted,
                            "F1":2*correct/(actual+predicted)})
    cm.to_csv(OUT/f"{name}_confusion.csv")
    metrics.to_csv(OUT/f"{name}_metrics.csv")
    accuracy = correct.sum()/actual.sum()
    print(f"\n{name} accuracy = {accuracy:.2%}")
    print(metrics.to_string(float_format="{:.2%}".format,na_rep="N/A"))
    return accuracy


def main():
    summary = []
    pooled = {}
    for i in TEST_FILES:
        truth = pd.read_csv(f"dataset_{i}.csv",usecols=KEY+["state_name"])
        pred = pd.read_csv(OUT/f"dataset_{i}_predictions.csv")
        df = truth.merge(pred,on=KEY,how="outer",validate="one_to_one")
        if df.empty or not df.state_name.isin(STATES).all() or not df.prediction.isin(STATES).all():
            raise ValueError(f"Missing or invalid labels or predictions in dataset {i}")
        row = {"dataset":i,"samples":len(df)}
        for labels in (STATES,list("ROD")):
            k = len(labels)
            y,p = df.state_name,df.prediction
            if k==3:
                y,p = y.str[0],p.str[0]
            cm = pd.crosstab(y,p).reindex(index=labels,columns=labels,fill_value=0)
            row[f"accuracy_{k}"] = evaluate(cm,f"dataset_{i}_{k}")
            pooled[k] = pooled.get(k,0)+cm
        summary.append(row)

    row = {"dataset":"pooled","samples":sum(r["samples"] for r in summary)}
    for k,cm in pooled.items():
        row[f"accuracy_{k}"] = evaluate(cm,f"pooled_{k}")
    summary.append(row)
    pd.DataFrame(summary).to_csv(OUT/"summary.csv",index=False)


if __name__ == "__main__":
    main()
