import numpy as np
import matplotlib.pyplot as plt

models = ["VAE", "GAN", "TRANSFORMER", "DIFFUSION"]

# Data (from your screenshot)
ssim = np.array([0.8472, 0.9063, 0.925, 0.9526])
deltae2000 = np.array([12.477, 10.107, 5.09, 2.3456])
lpips = np.array([0.236, 0.211, 0.196, 0.0829])

x = np.arange(len(models))
width = 0.6

fig, axes = plt.subplots(3, 1, figsize=(9, 10), constrained_layout=True)

# SSIM (linear, range zoomed with small padding)
ax = axes[0]
bars = ax.bar(x, ssim, width)
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.set_ylabel("SSIM (higher = better)")
ymin = max(0, ssim.min() - 0.02)
ymax = min(1.0, ssim.max() + 0.02)
ax.set_ylim(ymin, ymax)
ax.set_title("SSIM")
for rect, val in zip(bars, ssim):
    ax.annotate(f"{val:.4f}", xy=(rect.get_x()+rect.get_width()/2, val),
                xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=9)

# ΔE2000 (log scale to show wide spread)
ax = axes[1]
bars = ax.bar(x, deltae2000, width)
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.set_ylabel("ΔE2000 (lower = better)")
ax.set_yscale("log")  # use log scale to visualize large spread while keeping actual values
ax.set_title("ΔE2000 (log scale)")
# annotate values (place above bars, converting to linear loc)
for rect, val in zip(bars, deltae2000):
    ax.annotate(f"{val:.3f}", xy=(rect.get_x()+rect.get_width()/2, val),
                xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=9)

# LPIPS (linear, tight range)
ax = axes[2]
bars = ax.bar(x, lpips, width)
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.set_ylabel("LPIPS (lower = better)")
ymin = max(0, lpips.min() - 0.02)
ymax = lpips.max() + 0.02
ax.set_ylim(ymin, ymax)
ax.set_title("LPIPS")
for rect, val in zip(bars, lpips):
    ax.annotate(f"{val:.4f}", xy=(rect.get_x()+rect.get_width()/2, val),
                xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=9)

fig.suptitle("Model Metrics Comparison", fontsize=14)

plt.show()
plt.savefig('out.png')
