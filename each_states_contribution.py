import pandas as pd, numpy as np

S = ["R0","R1","R2","R3","R4","O2","O3","O4","D1","D2","D3","D4"]
RESULTS = "noise_tests_k0fiu_cq"

def pooled(sigma):
    M = 0
    for d in (1, 2, 3):
        c = pd.read_csv(f"{RESULTS}/sigma_{sigma}/dataset_{d}_12_confusion.csv", index_col=0)
        M = M + c.reindex(index=S, columns=S).fillna(0).values
    return M

A, B = pooled("0.00"), pooled("0.66")          # no noise vs 3x noise
share = A.sum(1) / A.sum()                      # how common each state is
recall_A = np.diag(A) / A.sum(1)
recall_B = np.diag(B) / B.sum(1)
contribution = share * (recall_A - recall_B) * 100   # in percentage points

for s, c in zip(S, contribution):
    print(s, round(c, 3))
print("sum of contributions:", round(contribution.sum(), 3))
print("overall accuracy drop:", round(100 * (np.trace(A)/A.sum() - np.trace(B)/B.sum()), 3))
print("D1 share of the drop (%):", round(100 * contribution[8] / contribution.sum(), 1))