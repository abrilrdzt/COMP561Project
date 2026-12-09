import numpy as np

def emission_probability();

def viterbi(current, transition):

    L = len(current)
    N = len(states)

    V = np.full((N, L), -np.inf)
    traceback = np.zeros((N, L), dtype=int)

    with np.errstate(divide="ignore"):
        log_T = np.log(transition)

    # Initialization: assume receptor starts in R0
    V[0, 0] = log_emission(current[0], 0)

    # Fill the dynamic programming table
    for t in range(1, L):

        for j in range(N):

            scores = V[:, t-1] + log_T[:, j]

            best_previous = np.argmax(scores)

            V[j, t] = (
                scores[best_previous]
                + log_emission(current[t], j)
            )

            traceback[j, t] = best_previous

    # Traceback
    path = np.zeros(L, dtype=int)

    path[-1] = np.argmax(V[:, -1])

    for t in range(L-1, 0, -1):
        path[t-1] = traceback[path[t], t]

    return path