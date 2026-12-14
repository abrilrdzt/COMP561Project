"""validation_figs.py -- makes the figures for the report.

Run it from the project folder:   python3 validation_figs.py
It reads the noise-test results and datasets 21-23, and saves 5 figures in a folder called figures/.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------------------
# 1. SETTINGS (the only part you might need to change)
# ---------------------------------------------------------------
RESULTS = "noise_tests_k0fiu_cq"     # folder made by run_noise_tests.py 
LEVELS = ["0.00", "0.22", "0.44", "0.66"]              # noise levels we tested (pA)
LEVEL_NAMES = ["none\n(0)", "real\n(0.22)", "2x\n(0.44)", "3x\n(0.66)"]   # labels for the x axis
STATES = ["R0", "R1", "R2", "R3", "R4", "O2", "O3", "O4", "D1", "D2", "D3", "D4"]
BLUE, ORANGE, RED = "#257de0", "#f47230", "#e03131"
SWEEP = 352                          # which sweep to show in figure 5 (it has an opening, so it is more interesting)
PUFF = "#fff1b8"                     # light yellow band = time when glutamate is on (5 to 6 ms)

Path("figures").mkdir(exist_ok=True)
plt.rcParams["axes.titleweight"] = "bold"      # every title in the figures is bold
plt.rcParams["axes.titlepad"] = 14   


def save(name):
    """Save the figure we just drew as a PNG (for looking) and a PDF (sharp, for the report)."""
    plt.savefig(f"figures/{name}.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"figures/{name}.pdf", bbox_inches="tight")
    plt.close()
    print("saved", name)


def load(level, dataset):
    """Return a table with the TRUE state and the PREDICTED state for every reading."""
    truth = pd.read_csv(f"dataset_2{dataset}.csv")          # the real answers
    guess = pd.read_csv(f"{RESULTS}/sigma_{level}/dataset_{dataset}_predictions.csv")   # the model's answers
    return truth.merge(guess, on=["sweep_id", "time_us"])    # line them up, row by row


# ---------------------------------------------------------------
# FIGURE 1: how does overall accuracy change with noise? Always D = the state that is most common, so if you always guess D, how often are you right?
# ---------------------------------------------------------------
summary = pd.read_csv(f"{RESULTS}/comparison.csv")
summary = summary[summary.source == "pooled"].sort_values("nominal_sigma_pA")   # one row per noise level

# the "always guess D" baseline: how often is the true state D?
truth_all = pd.concat([pd.read_csv(f"dataset_2{i}.csv", usecols=["state_name"]) for i in (1, 2, 3)])
always_d = (truth_all.state_name.str[0] == "D").mean() * 100

x = range(4)
plt.figure(figsize=(6, 3.6))
plt.plot(x, summary.accuracy_12 * 100, color=BLUE, marker="o", label="12 states")
plt.plot(x, summary.accuracy_3 * 100, color=ORANGE, marker="o", label="3 groups (R / O / D)")
plt.axhline(always_d, color="grey", linestyle="--")
plt.text(0, always_d + 0.7, f"always guess D ({always_d:.0f}%)", color="grey")
plt.xticks(x, LEVEL_NAMES)
plt.xlabel("Noise (RMS, pA)")
plt.ylabel("Readings labelled correctly (%)")
plt.ylim(50, 80)
plt.legend(loc="center right")
plt.title("Model accuracy with incrementing noise")
save("fig1_accuracy_vs_noise")


# ---------------------------------------------------------------
# FIGURE 2: how well is each of the 12 states found? (recall = % of a state's readings found)
# ---------------------------------------------------------------
table = []                                                   # one column per noise level
for level in LEVELS:
    metrics = pd.read_csv(f"{RESULTS}/sigma_{level}/pooled_12_metrics.csv", index_col=0)
    table.append(metrics.loc[STATES, "Recall"] * 100)
table = np.array(table).T                                    # rows = states, columns = noise levels

plt.figure(figsize=(5, 5))
plt.imshow(table, cmap="Blues", vmin=0, vmax=100, aspect="auto")      # darker blue = better
for row in range(12):
    for col in range(4):
        value = table[row, col]
        plt.text(col, row, f"{value:.1f}", ha="center", va="center",
                 color="white" if value > 55 else "black")             # write the number in each box
plt.xticks(range(4), LEVEL_NAMES)
plt.yticks(range(12), STATES)
plt.xlabel("Noise (RMS, pA)")
plt.colorbar(label="Recall (% of the state's readings found)")
plt.title("Per-state recall at each noise level")
save("fig2_recall_by_state")


# ---------------------------------------------------------------
# FIGURE 3: accuracy over the 30 ms sweep (puff = 5 to 6 ms)
# ---------------------------------------------------------------
plt.figure(figsize=(7, 3.6))
plt.axvspan(5, 6, color=PUFF)                                # shade the time when glutamate is on
plt.text(5.5, 42, "glutamate\non", ha="center", fontsize=8)  # say what the band is
colours = ["grey", "#9ccbf5", "#3f8fe6", "#0b3d91"]          # light to dark blue = more noise
for level, colour in zip(LEVELS, colours):
    both = pd.concat([load(level, i) for i in (1, 2, 3)])    # use all three datasets together
    correct = both.state_name == both.prediction              # True where the model got it right
    half_ms = both.time_us // 500                             # group readings into 0.5 ms chunks
    accuracy = correct.groupby(half_ms).mean() * 100
    plt.plot(accuracy.index * 0.5, accuracy.values, color=colour, label=f"{level} pA")
plt.xlabel("Time in the 30 ms sweep (ms)")
plt.ylabel("Readings labelled correctly (%)")
plt.ylim(40, 102)
plt.legend(title="Noise", loc="upper right")
plt.title("Decoding accuracy over time, averaged across sweeps")
save("fig3_accuracy_over_time")


# ---------------------------------------------------------------
# FIGURE 4: where do the mistakes go? (real noise only)
# ---------------------------------------------------------------
counts = pd.read_csv(f"{RESULTS}/sigma_0.22/pooled_12_confusion.csv", index_col=0).loc[STATES, STATES]
percent = counts.div(counts.sum(axis=1), axis=0) * 100      # each row adds up to 100%

plt.figure(figsize=(6, 5.5))
plt.imshow(percent.values, cmap="Blues", vmin=0, vmax=100)
for row in range(12):
    for col in range(12):
        value = percent.values[row, col]
        if value >= 1:                                       # skip tiny numbers so it stays readable
            plt.text(col, row, f"{value:.0f}", ha="center", va="center", fontsize=7,
                     color="white" if value > 55 else "black")
plt.xticks(range(12), STATES, fontsize=8)
plt.yticks(range(12), STATES, fontsize=8)
plt.xlabel("Predicted state")
plt.ylabel("True state")
plt.colorbar(label="% of the true state's readings")
plt.title("True vs decoded state\n at the real noise level (0.22 pA)")
save("fig4_confusion_matrix")


# ---------------------------------------------------------------
# FIGURE 5: one sweep, true states vs what the model decoded (no noise, real noise, 3x noise)
# ---------------------------------------------------------------
def example_sweep_figure(sweep, start_ms=0, end_ms=30):
    """Draw and save the example-sweep figure for one sweep (0 to 399 in dataset 2).
    start_ms and end_ms choose which part of the 30 ms sweep to show (for example 4.5 and 12 to zoom in on the puff)."""

    def one_sweep(level):
        """Readings of this sweep, between start_ms and end_ms, for one noise level."""
        data = load(level, 2)                                # dataset 2 (file dataset_22.csv)
        return data[(data.sweep_id == sweep) & (data.time_us >= start_ms * 1000) & (data.time_us < end_ms * 1000)]

    number = {name: i for i, name in enumerate(STATES)}      # R0 -> 0, R1 -> 1, ... so we can plot states as heights

    fig, (top, p0, p1, p2) = plt.subplots(4, 1, figsize=(7, 8), sharex=True)

    real = one_sweep("0.22")
    time_ms = real.time_us / 1000
    top.plot(time_ms, real.noisy_current_pA, color="lightgrey")   # what the model sees at real noise
    top.plot(time_ms, real.current_pA, color="black")             # the clean current underneath
    top.set_ylabel("Current (pA)")
    top.set_title(f"Example sweep (dataset 2, sweep {sweep} of 400)")

    panels = ((p0, "0.00", "no noise"), (p1, "0.22", "real noise\n(0.22 pA)"), (p2, "0.66", "3x noise\n(0.66 pA)"))
    for panel, level, label in panels:
        data = one_sweep(level)
        panel.step(time_ms, data.state_name.map(number), color="black", linewidth=3, label="true")
        panel.step(time_ms, data.prediction.map(number), color=RED, label="decoded")
        panel.set_yticks(range(12), STATES, fontsize=7)
        panel.set_ylabel(label)
    p2.set_xlabel("Time (ms)")

    for panel in (top, p0, p1, p2):
        panel.axvspan(5, 6, color=PUFF, label="glutamate on (5-6 ms)" if panel is p0 else None)   # shade the puff
    p0.legend(loc="center right", bbox_to_anchor=(1.0, 0.4), fontsize=8)
    save(f"fig5_example_sweep_{sweep}")


example_sweep_figure(352)                                    # a sweep that stays desensitized
example_sweep_figure(358)                                    # a sweep that recovers
example_sweep_figure(200)   

# ---------------------------------------------------------------
# FIGURE 6: does reading the current faster help? (numbers made by fast_dt.py)
# Faster readings are noisier, so the information per millisecond stays the same (realistic case)
# One line per state, plus the overall accuracy (orange, with a glow)
# ---------------------------------------------------------------
fast = pd.read_csv("fast_dt_results.csv")                        # needs to be in the project folder
fast = fast[fast.noise_mode == "same information"]               # keep only the realistic noise

# colours: one gradient per group, light to dark = more glutamate bound
# greys = resting states, blues = open states, reds = desensitized states
# (picked by hand so that neighbouring shades are clearly different)
line_colours = {"R0": "#bdbdbd", "R1": "#8f8f8f", "R2": "#656565", "R3": "#3b3b3b", "R4": "#000000",
                "O2": "#9ccbf5", "O3": "#3f8fe6", "O4": "#0b3d91",
                "D1": "#ffb4a0", "D2": "#ff6b4a", "D3": "#c4161c", "D4": "#5c0a1e"}

YELLOW = "#f5b800"                                               # a golden yellow (pale yellow is hard to see on white)

plt.figure(figsize=(7, 4.4))
plt.plot(fast.dt_us, fast.accuracy_12, color=YELLOW, linewidth=12, alpha=0.25, zorder=2, solid_capstyle="round")      # the glow
plt.plot(fast.dt_us, fast.accuracy_12, color=YELLOW, marker="o", linewidth=3, markersize=8, zorder=3, label="all 12 states (overall)")
for state in STATES:
    plt.plot(fast.dt_us, fast[f"recall_{state}"], color=line_colours[state], marker="o", markersize=4, linewidth=1.5, label=state)
    if state == "R4":
        plt.plot([], [], color="none", label=" ")                 # an empty legend entry, so that O2 starts the second column
plt.xscale("log")
plt.gca().invert_xaxis()                                         # slow (real recording) on the left, fast on the right
ticks = [f"{dt:g}\n({sigma:.2f})" for dt, sigma in zip(fast.dt_us, fast.sigma_pA)]
plt.xticks(fast.dt_us, ticks)                                    # under each tick: the noise per reading
plt.minorticks_off()
plt.xlabel("Time between readings in µs (noise per reading in pA)")
plt.ylabel("Correctly found (%)")
plt.ylim(-3, 105)
plt.title("Decoding accuracy under faster readings")
plt.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, ncol=2)    # legend outside the plot, on the right
save("fig6_faster_readings")