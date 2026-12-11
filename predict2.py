"""Run python3 predict_bw.py in COMP561Project. Requires numpy, pandas, scipy."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.linalg import expm

STATES = np.array("R0 R1 R2 R3 R4 O2 O3 O4 D1 D2 D3 D4".split())
MEANS = np.array([0,0,0,0,0,-.54,-.90,-1.26,0,0,0,0])
SIGMA = .22
K = len(STATES)
KEY = ["sweep_id","time_us"]
OUT = Path("hmm_results")
FILES = (1,2,3)


def read_sweeps(i):
    # Exclude labels and clean current entirely. Time is the first array axis.
    cols = KEY + ["noisy_current_pA","glutamate_on"]
    df = pd.read_csv(f"dataset_{i}.csv", usecols=cols).sort_values(KEY)
    if df.empty or df.duplicated(KEY).any() or not np.isfinite(df.to_numpy()).all():
        raise ValueError(f"Invalid or duplicate samples in dataset {i}")
    sizes = df.groupby("sweep_id").size()
    if sizes.nunique()!=1 or sizes.iloc[0]<2:
        raise ValueError("Expected equal sweep lengths of at least two samples")
    shape = (len(sizes), sizes.iloc[0])
    flags = df.glutamate_on.to_numpy().reshape(shape)
    if not np.isin(flags,[0,1]).all() or not (flags==flags[0]).all():
        raise ValueError("Expected a common binary pulse schedule within each dataset")
    current = df.noisy_current_pA.to_numpy(float).reshape(shape).T.copy()
    return df[KEY].copy(), current, flags[0].astype(int)


def initial_transition():
    # Use the project graph with illustrative rates per second as starting guesses.
    # expm allows multiple jumps in 20 us. Impossible transitions remain zero.
    matrices = []
    for binding in (0, 100000):
        Q = np.zeros((K,K))
        for j in range(1,5):
            Q[j-1,j] = (5-j)*binding                  # R chain
            Q[j,j-1] = j*5000
            Q[j,j+7], Q[j+7,j] = j*1000, 10          # Rj <-> Dj
            if j>=2:
                Q[j,j+3], Q[j+3,j] = j*5000, 1000    # Rj <-> Oj
                Q[j+6,j+7] = (5-j)*binding           # D chain
                Q[j+7,j+6] = (j-1)*5000
        Q -= np.diag(Q.sum(axis=1))
        A = np.maximum(expm(Q*20e-6),0)
        matrices.append(A/A.sum(axis=1,keepdims=True))
    return np.array(matrices)


def log_emissions(x):
    return -.5*((x[...,None]-MEANS)/SIGMA)**2 - np.log(SIGMA*np.sqrt(2*np.pi))


def fit_model(x, phase, iterations):
    # x has shape (time, sweeps). Each sweep starts independently in R0.
    T, n = x.shape
    A = initial_transition()
    B = log_emissions(x)
    constant = B[0,:,0].sum()
    offsets = B.max(axis=2)
    constant += offsets[1:].sum()
    B -= offsets[:,:,None]
    np.exp(B,out=B)
    alpha = np.empty_like(B)
    scales = np.ones_like(x)
    history = []

    for step in range(iterations+1):
        # Forward pass with scaling to avoid underflow.
        alpha[0] = 0
        alpha[0,:,0] = 1
        for t in range(1,T):
            raw = (alpha[t-1] @ A[phase[t]]) * B[t]
            scales[t] = raw.sum(axis=1)
            alpha[t] = raw / scales[t,:,None]
        ll = constant + np.log(scales[1:]).sum()
        if not np.isfinite(ll):
            raise ArithmeticError("Nonfinite likelihood. Check current units and input values.")
        history.append(ll)
        print(f"  iteration {step}, log likelihood {ll:.4f}",flush=True)
        if step==iterations or (step and abs(ll-history[-2])/x.size < 1e-7):
            break

        # Backward pass. Sum expected transition counts over all training sweeps.
        beta = np.ones((n,K))
        counts = np.zeros_like(A)
        for t in range(T-1,0,-1):
            g = phase[t]
            future = B[t]*beta/scales[t,:,None]
            counts[g] += A[g]*(alpha[t-1].T @ future)
            beta = future @ A[g].T

        # Update each row separately. Keep unvisited rows unchanged.
        totals = counts.sum(axis=2,keepdims=True)
        np.divide(counts,totals,out=A,where=totals>0)
    return A, history


def viterbi(x,phase,A):
    T,n = x.shape
    with np.errstate(divide="ignore"):
        logA = np.log(A)
    score = np.full((n,K),-np.inf)
    score[:,0] = 0
    back = np.zeros((T,n,K),dtype=np.int8)
    for t in range(1,T):
        candidates = score[:,:,None] + logA[phase[t]]
        back[t] = candidates.argmax(axis=1)
        score = candidates.max(axis=1) + log_emissions(x[t])
    path = np.empty((T,n),dtype=np.int8)
    path[-1] = score.argmax(axis=1)
    for t in range(T-1,0,-1):
        path[t-1] = back[t,np.arange(n),path[t]]
    return STATES[path.T].ravel()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations",type=int,default=30)
    args = parser.parse_args()
    if args.iterations<1:
        parser.error("Use at least one iteration")
    OUT.mkdir(exist_ok=True)
    data = {i:read_sweeps(i) for i in FILES}
    for test in FILES:
        train = [i for i in FILES if i!=test]
        print(f"Training on {train}, testing on {test}",flush=True)
        phase = data[train[0]][2]
        if not np.array_equal(phase,data[train[1]][2]):
            raise ValueError("Training datasets need matching pulse schedules")
        # Stack sweeps side by side so no transitions cross sweep boundaries.
        x = np.concatenate([data[i][1] for i in train],axis=1)
        A,history = fit_model(x,phase,args.iterations)
        np.savez(OUT/f"dataset_{test}_model.npz",transition=A,training=train,
                 log_likelihood=history,states=STATES,means=MEANS,sigma=SIGMA)
        keys,current,flags = data[test]
        result = keys.copy()
        result["prediction"] = viterbi(current,flags,A)
        result.to_csv(OUT/f"dataset_{test}_predictions.csv",index=False)
