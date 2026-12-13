import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("cc_share.csv").query("domain == 'all'")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True, layout="constrained")
for ax, lang, name, color in zip(axes, ["en", "ru"], ["Английский", "Русский"], ["#315592", "#0B7765"]):
    part = df[df.lang == lang]
    ax.fill_between(part.year, 100 * part.ci_low, 100 * part.ci_high,
                    color=color, alpha=0.15, label="95% интервал")
    ax.plot(part.year, 100 * part.corrected_share, "o-", color=color, label="С поправкой")
    ax.plot(part.year, 100 * part.raw_share, "o--", color="#A65B21", label="До поправки", ms=4)
    ax.set_title(name, loc="left")
    ax.set_xticks(part.year)
    ax.set_ylim(0, 35)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.tick_params(length=0, pad=6)
axes[0].set_ylabel("Доля текстов, %")
axes[0].legend(frameon=False, loc="upper left", fontsize=9)
fig.savefig("results/share.png", dpi=125)
