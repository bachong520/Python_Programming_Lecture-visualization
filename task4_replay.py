"""Task #4 — 我的自选图：学习回放（learning replay）

问题：一个分类器是"怎么学会"的？只看最终那张图，你永远看不到它中途的样子。
做法：把 data/learning_states.npz 里保存的 301 组 (W, b) 当成胶片，
      挑 6 个 epoch 印成一张连续画面，再配一条准确率曲线，说明"什么时候学会的"。

这不是重新训练：W、b 都是别人存好的，这个脚本只负责把它们翻译成图。
输出：outputs/task4_replay.png
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

INK, MUTED, GRID = "#1F2A30", "#6B7C85", "#DCE3E7"
FILL = ["#D9E7F3", "#F7E5CF", "#D8EBE2"]
POINT = ["#2F6F9F", "#B4692C", "#2E7D64"]
CLASS_LEVELS = [-0.5, 0.5, 1.5, 2.5]

# ---------------------------------------------------------------- 复原 main.py 的划分与标准化
iris = load_iris()
X = iris.data[:, 2:4]          # x₃ 花瓣长, x₄ 花瓣宽
y = iris.target
train, val = train_test_split(np.arange(len(y)), test_size=0.3,
                              stratify=y, random_state=42)
scaler = StandardScaler().fit(X[train])     # 只用训练行 fit，和 main.py 一致

# ---------------------------------------------------------------- 读回放数据
states = np.load(ROOT / "data" / "learning_states.npz")
W_all, b_all = states["weights"], states["biases"]      # (301,2,3), (301,3)
hist = np.genfromtxt(ROOT / "data" / "learning_history.csv", delimiter=",", names=True)
print("epochs:", W_all.shape[0], " 历史记录:", len(hist))

# 自检：用第 300 个 epoch 的 W、b 算验证准确率，应等于 csv 里的 0.9111
p = val
z = scaler.transform(X[p]) @ W_all[-1] + b_all[-1]
acc = (z.argmax(1) == y[p]).mean()
print("用 W[300] 复算验证准确率 = %.4f（csv 中为 %.4f）" % (acc, hist["val_accuracy"][-1]))

# ---------------------------------------------------------------- 网格（标准化空间里预测，画在原始厘米上）
xx = np.linspace(0.6, 7.3, 160)
yy = np.linspace(-0.1, 2.8, 120)
XX, YY = np.meshgrid(xx, yy)
grid_raw = np.c_[XX.ravel(), YY.ravel()]
grid_std = scaler.transform(grid_raw)

EPOCHS = [0, 5, 15, 50, 150, 300]

# ---------------------------------------------------------------- 画：上 2×3 帧 + 下 1 条曲线
fig = plt.figure(figsize=(12, 8.2), layout="constrained")
gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.62])

for i, e in enumerate(EPOCHS):
    ax = fig.add_subplot(gs[i // 3, i % 3])
    logits = grid_std @ W_all[e] + b_all[e]          # (19200,3)
    region = logits.argmax(1).reshape(XX.shape)

    ax.contourf(XX, YY, region, levels=CLASS_LEVELS,
                cmap=ListedColormap(FILL), norm=BoundaryNorm(CLASS_LEVELS, len(FILL)),
                antialiased=True)
    ax.contour(XX, YY, region, levels=[0.5, 1.5], colors=INK, linewidths=0.7)
    for k in range(3):
        m = (y == k)
        ax.scatter(X[m, 0], X[m, 1], s=14, color=POINT[k], edgecolors="white",
                   linewidths=0.5, label=iris.target_names[k])

    ax.set_xlim(0.6, 7.3); ax.set_ylim(-0.1, 2.8)
    ax.set_xlabel("petal length $x_3$ (cm)", fontsize=8)
    ax.set_ylabel("petal width $x_4$ (cm)", fontsize=8)
    ax.tick_params(labelsize=7, colors=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6, ls=":")
    ax.set_axisbelow(True)
    ax.set_title("epoch %d · val %.1f%%" % (e, 100 * hist["val_accuracy"][e]),
                 loc="left", fontsize=9)
    if i == 0:
        ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none",
                  framealpha=0.85, fontsize=7)

# 曲线：训练集实线，验证集虚线，标出上面 6 帧的位置
axc = fig.add_subplot(gs[2, :])
axc.plot(hist["epoch"], hist["train_accuracy"], color=POINT[0], lw=1.4, label="train")
axc.plot(hist["epoch"], hist["val_accuracy"], color=POINT[1], lw=1.4, ls="--", label="validation")
for e in EPOCHS:
    axc.axvline(e, color=MUTED, lw=0.6, ls=":", alpha=0.8)
axc.scatter([hist["epoch"][e] for e in EPOCHS],
            [hist["val_accuracy"][e] for e in EPOCHS],
            s=22, color=POINT[1], edgecolors="white", zorder=5)
axc.set_xlim(0, 300); axc.set_ylim(0.15, 1.02)
axc.set_xlabel("epoch", fontsize=9)
axc.set_ylabel("accuracy", fontsize=9)
axc.tick_params(labelsize=7, colors=MUTED)
for side in ("top", "right"):
    axc.spines[side].set_visible(False)
axc.grid(alpha=0.25, lw=0.6, ls=":")
axc.set_axisbelow(True)
axc.legend(loc="lower right", frameon=False, fontsize=8)
axc.set_title("Where the six frames sit: validation plateaus near epoch 150, training keeps climbing",
              loc="left", fontsize=9)

fig.savefig(OUT / "task4_replay.png", dpi=160)
plt.close(fig)
print("已保存:", OUT / "task4_replay.png")
