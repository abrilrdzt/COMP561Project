import numpy as np

def emission_probability();

def viterbi(observations, transitions, means, initial):

    N = len(means)         
    L = len(observations)  

    # Dynamic programming and traceback tables
    V = np.full((N, L), -np.inf)
    B = np.zeros((N, L), dtype=int)

    with np.errstate(divide="ignore"):
        log_T = np.log(transitions)
        log_I = np.log(initial)

    # 1. Initialization
    for beta in range(N):
        V[beta, 0] = (
            log_I[beta]
            + emission_probability(observations[0], means[beta])
        )

    # 2. Recurrence
    for i in range(1, L):

        # Select transition matrix for this time interval
        T = log_T if log_T.ndim == 2 else log_T[i - 1]

        for beta in range(N):

            scores = V[:, i - 1] + T[:, beta]

            V[beta, i] = (
                np.max(scores)
                + emission_probability(observations[i], means[beta])
            )

            B[beta, i] = np.argmax(scores)

    # 3. Termination
    path = np.zeros(L, dtype=int)
    path[L - 1] = np.argmax(V[:, L - 1])

    # 4. Traceback
    for i in range(L - 1, 0, -1):
        path[i - 1] = B[path[i], i]

    return path
