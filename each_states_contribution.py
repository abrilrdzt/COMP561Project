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

#error breakdown:

S = ["R0","R1","R2","R3","R4","O2","O3","O4","D1","D2","D3","D4"]
RESULTS = "noise_tests_k0fiu_cq"
ZERO = [0,1,2,3,4,8,9,10,11]                     # the nine states that read 0 pA

def pooled(sigma):
    M = 0
    for d in (1, 2, 3):
        c = pd.read_csv(f"{RESULTS}/sigma_{sigma}/dataset_{d}_12_confusion.csv", index_col=0)
        M = M + c.reindex(index=S, columns=S).fillna(0).values
    return M

for sigma in ["0.00", "0.22"]:
    M = pooled(sigma)
    off = M.copy(); np.fill_diagonal(off, 0)     # errors only
    errors = off.sum()
    print(f"--- noise {sigma} pA ---")
    print("readings:", int(M.sum()), " errors:", int(errors), f"({100*errors/M.sum():.1f}%)")
    print("errors between 0 pA states (%):", round(100 * off[np.ix_(ZERO, ZERO)].sum() / errors, 1))
    print("R0<->D1 share of errors (%):", round(100 * (off[0, 8] + off[8, 0]) / errors, 1))
    print("D1->R0 share of errors (%):", round(100 * off[8, 0] / errors, 1))
    print("R0->D1 share of errors (%):", round(100 * off[0, 8] / errors, 1))
    print("D1 readings labelled R0 (%):", round(100 * M[8, 0] / M[8].sum(), 1))
    print("R0 readings labelled D1 (%):", round(100 * M[0, 8] / M[0].sum(), 1))
