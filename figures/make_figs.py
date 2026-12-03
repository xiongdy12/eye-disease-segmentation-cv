import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})


def box(ax, xc, yc, w, h, lines, fs=6.8, bold_first=False):
    ax.add_patch(FancyBboxPatch((xc - w / 2, yc - h / 2), w, h, boxstyle="round,pad=0.0,rounding_size=0.06",
                                lw=1.1, ec="black", fc="white", zorder=2))
    txt = "\n".join(lines)
    ax.text(xc, yc, txt, ha="center", va="center", fontsize=fs, zorder=3, linespacing=1.25,
            fontweight="bold" if bold_first and len(lines) == 1 else "normal")


def arrow(ax, x0, y0, x1, y1, ls="-", lw=1.1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=lw, ls=ls, color="black", mutation_scale=7,
                                shrinkA=0, shrinkB=0), zorder=1)


def line(ax, xs, ys, ls="-", lw=1.1):
    ax.plot(xs, ys, color="black", lw=lw, ls=ls, zorder=1, solid_capstyle="butt")


# =====================================================================================
# Architecture: DeepLabV3+ with ResNet-18 encoder
# =====================================================================================
fig, ax = plt.subplots(figsize=(6.6, 4.1))
ax.set_xlim(0, 10.2); ax.set_ylim(-0.25, 6.2); ax.axis("off")

W, H = 2.75, 0.56
xe, xm, xd = 1.55, 5.05, 8.65          # column centres
ax.text(xe, 6.0, "Encoder: ResNet-18 (ImageNet-pretrained)", ha="center", fontsize=7.6, fontweight="bold")
ax.text(xm, 6.0, "Low-level features & ASPP", ha="center", fontsize=7.6, fontweight="bold")
ax.text(xd, 6.0, "Decoder & segmentation head", ha="center", fontsize=7.6, fontweight="bold")

enc = [("Input image", "3 × 256 × 256"), ("Conv 7×7/2, BN, ReLU*", "64 × 128 × 128"),
       ("MaxPool + Layer1*", "64 × 64 × 64"), ("Layer2 (2 basic blocks)", "128 × 32 × 32"),
       ("Layer3 (2 basic blocks)", "256 × 16 × 16"), ("Layer4 (dilated, rate 2)", "512 × 16 × 16")]
ye = [5.4, 4.6, 3.8, 3.0, 2.2, 1.4]
for (a, b), y in zip(enc, ye):
    box(ax, xe, y, W, H, [a, b])
for y0, y1 in zip(ye[:-1], ye[1:]):
    arrow(ax, xe, y0 - H / 2, xe, y1 + H / 2)

# low-level projection (middle, aligned with Layer1)
box(ax, xm, 3.8, W, H, ["1×1 conv, BN, ReLU", "48 × 64 × 64"])
arrow(ax, xe + W / 2, 3.8, xm - W / 2, 3.8, ls="--")

# ASPP branches
ax.text(xm, 3.33, "ASPP (each branch: 256 channels)", ha="center", fontsize=6.4, style="italic")
br = ["1×1 conv", "3×3 sep. conv, rate 12", "3×3 sep. conv, rate 24", "3×3 sep. conv, rate 36", "Image pooling + 1×1 conv"]
yb = [2.95, 2.47, 1.99, 1.51, 1.03]
hb = 0.36
xbus_in = xe + W / 2 + 0.3
line(ax, [xe + W / 2, xbus_in], [1.4, 1.4])
line(ax, [xbus_in, xbus_in], [yb[-1], yb[0]])
for t, y in zip(br, yb):
    box(ax, xm, y, W, hb, [t], fs=6.4)
    arrow(ax, xbus_in, y, xm - W / 2, y)
xbus_out = xm + W / 2 + 0.22
for y in yb:
    line(ax, [xm + W / 2, xbus_out], [y, y])
line(ax, [xbus_out, xbus_out], [yb[-1], yb[0]])

# decoder column (bottom-up)
yd = [1.4, 2.2, 3.0, 3.8, 4.6, 5.4]
dec = [("Concat (1,280) → 1×1 conv,", "BN, ReLU, dropout: 256 × 16 × 16"), ("Bilinear upsampling ×4", "256 × 64 × 64"),
       ("Concatenate", "304 × 64 × 64"), ("3×3 sep. conv, BN, ReLU", "256 × 64 × 64"),
       ("1×1 conv (classifier)", "10 × 64 × 64"), ("Bilinear upsampling ×4 + softmax", "10 × 256 × 256")]
for (a, b), y in zip(dec, yd):
    box(ax, xd, y, W, H, [a, b])
arrow(ax, xbus_out, 1.4, xd - W / 2, 1.4, ls=":")
for y0, y1 in zip(yd[:-1], yd[1:]):
    arrow(ax, xd, y0 + H / 2, xd, y1 - H / 2, ls=":")
# low-level features into the concatenation
xr = xm + W / 2 + 0.42
line(ax, [xm + W / 2, xr], [3.8, 3.8], ls="--")
line(ax, [xr, xr], [3.8, 3.0], ls="--")
arrow(ax, xr, 3.0, xd - W / 2, 3.0, ls="--")
ax.text(xm, 5.15, "Output: pixel-wise map of\n9 classes + background", ha="center", va="center", fontsize=6.8)
arrow(ax, xd - W / 2, 5.4, xm + 1.05, 5.25, ls=":")

# legend
ax.add_patch(FancyBboxPatch((0.15, -0.2), 9.9, 0.62, boxstyle="round,pad=0.0,rounding_size=0.06", lw=0.9,
                            ec="black", fc="white"))
ax.text(0.3, 0.24, "* frozen during training (stem and Layer1)     sep.: depthwise-separable     "
        "Shapes: channels × height × width", fontsize=6.3, va="center")
ly = -0.03
for x0, ls, t in [(0.3, "-", "Encoder path"), (2.55, "--", "Low-level skip"), (4.95, ":", "Decoder path")]:
    line(ax, [x0, x0 + 0.55], [ly, ly], ls=ls)
    ax.text(x0 + 0.65, ly, t, fontsize=6.3, va="center")
fig.savefig("fig_architecture.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig("fig_architecture.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
plt.close(fig)

# =====================================================================================
# Workflow
# =====================================================================================
fig, ax = plt.subplots(figsize=(6.4, 3.25))
ax.set_xlim(0, 10.6); ax.set_ylim(0, 6.15); ax.axis("off")
cols = {
    "(a) Data preparation": [
        ("Public dataset (Sharmin et al.)", "10 classes, 5,335 originals"),
        ("Polygon annotation (Roboflow)", "1,678 images + export copies"),
        ("Exclude retinitis pigmentosa", "9 classes, 2,697 images"),
        ("Same-eye detection: embedding", "candidates + ORB/RANSAC → 597 groups"),
        ("Eye-level grouped, stratified", "5-fold cross-validation"),
        ("Resize 256 × 256, normalization", "augmentation, balanced sampling"),
    ],
    "(b) Model development": [
        ("ResNet-18 encoder (ImageNet)", "4 encoder variants, 4 decoders"),
        ("Screening on fold 1", "3 learning rates × 3 seeds (10 epochs)"),
        ("Select best configuration", "DeepLabV3+, LR 1e-4 (val. Dice)"),
        ("Final training", "5 folds × 3 seeds (100 epochs)"),
        ("Out-of-fold evaluation", "Dice, IoU, balanced acc., macro F1"),
        ("Image-level split comparison", "+ external validation (RFMiD)"),
    ],
    "(c) Deployment": [
        ("Trained model exported", "(PyTorch weights)"),
        ("Flask inference API", "resize, normalize, predict"),
        ("Next.js web interface", "image upload"),
        ("Go authentication service", "login / registration"),
        ("Result page: original image,", "segmentation overlay, class"),
        ("Screening support for", "healthcare workers"),
    ],
}
xs = [1.7, 5.3, 8.9]; W2, H2 = 3.2, 0.66
ys = [5.15, 4.3, 3.45, 2.6, 1.75, 0.9]
for x, (title, items) in zip(xs, cols.items()):
    ax.text(x, 5.85, title, ha="center", fontsize=8.2, fontweight="bold")
    for (a, b), y in zip(items, ys):
        box(ax, x, y, W2, H2, [a, b], fs=6.5)
    for y0, y1 in zip(ys[:-1], ys[1:]):
        arrow(ax, x, y0 - H2 / 2, x, y1 + H2 / 2)
for x0, x1 in [(xs[0], xs[1]), (xs[1], xs[2])]:
    arrow(ax, x0 + W2 / 2 + 0.03, 3.03, x1 - W2 / 2 - 0.03, 3.03)
fig.savefig("fig_workflow.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig("fig_workflow.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
plt.close(fig)
print("done")
