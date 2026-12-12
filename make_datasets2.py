import numpy as np
import pandas as pd

HIGH_NOISE_RMS_PA = 0.44       # Double noise
VERY_HIGH_NOISE_RMS_PA = 0.66  # Triple noise

SEEDS = [1, 2, 3]


if __name__ == "__main__":

    for i, seed in enumerate(SEEDS, start=1):

        # Read original dataset
        df = pd.read_csv(f"dataset_{i}.csv")

        # Extract noise-free current
        clean = df["current_pA"].to_numpy()

        # Double Gaussian noise
        rng_high = np.random.default_rng(seed + 2000)
        noisy_high = clean + rng_high.normal(
            0.0, HIGH_NOISE_RMS_PA, size=clean.size
        )

        # Triple Gaussian noise
        rng_very_high = np.random.default_rng(seed + 3000)
        noisy_very_high = clean + rng_very_high.normal(
            0.0, VERY_HIGH_NOISE_RMS_PA, size=clean.size
        )

        # Add two new columns
        df["noisy_current_0.44_pA"] = noisy_high.round(3)
        df["noisy_current_0.66_pA"] = noisy_very_high.round(3)

        # Save a copy with the new name
        df.to_csv(f"dataset_2{i}.csv", index=False)

        # Verify noise levels
        noise = df["noisy_current_pA"] - clean
        noise_high = df["noisy_current_0.44_pA"] - clean
        noise_very_high = df["noisy_current_0.66_pA"] - clean

        print(f"\ndataset_2{i}.csv: {len(df)} rows")
        print(f"Original noise std = {noise.std():.3f} pA")
        print(f"Double noise std   = {noise_high.std():.3f} pA")
        print(f"Triple noise std   = {noise_very_high.std():.3f} pA")