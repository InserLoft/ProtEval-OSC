"""Introducing ProtEval banner v4, 1200x800, Inserloft Research theme.

v4: back to the centered v2 direction, but pure Research — NO Dédalo at all
(Corona, 2026-12-08: Inserloft Research does not use Dédalo). That means no
labyrinth, no greca, no red thread. Black / white / grays only, soft glow,
one short gray hairline. Open Sans only, no emojis. Built with code.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import matplotlib.patheffects as pe

FONTS = "/home/hatch/workspace/fonts"
for f in ["OpenSans-normal-400.ttf", "OpenSans-normal-600.ttf",
          "OpenSans-normal-700.ttf", "OpenSans-normal-800.ttf"]:
    fm.fontManager.addfont(f"{FONTS}/{f}")
plt.rcParams["font.family"] = "Open Sans"

W, H = 1200, 800
fig = plt.figure(figsize=(12, 8), dpi=100)
fig.patch.set_facecolor("#000000")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
ax.set_facecolor("#000000")

GRAY = "#a1a1a6"
LIGHT = "#d1d1d6"

# Soft radial glow behind the headline (white, fading out).
yy, xx = np.mgrid[0:400, 0:800]
g = np.exp(-(((xx - 400) / 280.0) ** 2 + ((yy - 200) / 140.0) ** 2))
rgba = np.dstack([np.ones_like(g), np.ones_like(g), np.ones_like(g), g * 0.20])
ax.imshow(rgba, extent=(200, 1000, 280, 620), interpolation="bilinear",
          aspect="auto", zorder=1)

# Headline with halo.
ax.text(600, 600, "Introducing", fontsize=46, color=LIGHT, weight="400",
        ha="center", va="center", zorder=2)
t = ax.text(600, 465, "ProtEval", fontsize=155, color="#ffffff", weight="800",
            ha="center", va="center", zorder=3)
t.set_path_effects([
    pe.withStroke(linewidth=22, foreground="#ffffff", alpha=0.05),
    pe.withStroke(linewidth=10, foreground="#ffffff", alpha=0.10),
])

# Short gray hairline (monochrome, not the Dédalo thread).
ax.plot([545, 655], [355, 355], color="#3a3a3c", linewidth=2,
        solid_capstyle="butt", zorder=3)

# Tagline: what ProtEval is, no comparison to other benchmarks.
ax.text(600, 295, "The benchmark for protein-generating models.",
        fontsize=29, color=LIGHT, weight="400", ha="center", va="center",
        zorder=2)
ax.text(600, 245, "pass@k  ·  48 completion tasks",
        fontsize=20, color=GRAY, weight="400", ha="center", va="center",
        zorder=2)

# Bottom line.
ax.text(80, 80, "ProtEval OSC  ·  Open Source", fontsize=18, color=GRAY,
        weight="600", ha="left", va="center")
ax.text(1120, 80, "research.inserloft.com", fontsize=18, color=GRAY,
        weight="400", ha="right", va="center")

out = "/home/hatch/workspace/proteval/assets/banner-introducing-1200x800-v4.png"
fig.savefig(out, dpi=100, facecolor="#000000")
print("wrote", out)
