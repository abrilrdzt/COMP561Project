import numpy as np
import pandas as pd

# Increased noise standard deviation (original = 0.22 pA)
SIGMA = 0.44

# Fixed seed for reproducibility
rng = np.random.default_rng(42)

for i in range(1, 4):

    # Load original dataset
    df = pd.read_csv(f"dataset_{i}.csv")

    # Generate Gaussian noise
    noise = rng.normal(0, SIGMA, len(df))

    # Add noise to the noise-free current
    df["noisy_current_0.44_pA"] = (
        df["current_pA"] + noise
    ).round(3)

    # Save new dataset without modifying the original
    df.to_csv(f"dataset_2{i}.csv", index=False)

    print(f"Created dataset_2{i}.csv")