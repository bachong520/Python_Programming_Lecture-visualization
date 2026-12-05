# Iris 分类器可视化 · Python 程序设计 Project 5

用 Matplotlib 把分类器算出来的**数字**翻译成**能读的图**：二维决策区域、三维决策平面、三维概率场，外加一张自选图（学习回放）。

模型、数据划分、训练都由课程提供的 `main.py` 完成；本仓库只负责**绘图与解释**——所有绘图函数都在 `tasks.py` 里。

| 留出集（45 朵） | 准确率 |
|---|---|
| 逻辑回归 | 41 / 45 = **91.1 %** |
| 随机森林 | 43 / 45 = **95.6 %** |

---

## 这是什么

这是一个"可视化"项目，不是"建模"项目。给定一个已经训练好的模型和一张 120 × 160 的探针网格，你要回答四个问题：

1. **决策区域长什么样？** → 19200 个格点的类别 → 色块（`logistic_regions.png`、`forest_regions.png`）
2. **每个类别的概率怎么分布？** → `(120,160,3)` 的概率张量 → 三联热图（`*_probabilities.png`）
3. **三维特征的边界在哪？** → 解一次方程 `s = 0` → 一张平面（`boundary_3d.png`）
4. **三维概率场怎么读？** → 1815 个探针 + 二等分求等值面 → 概率体（`probability_3d.png`）

第五张图是自己提的问题：**模型是"怎么学会"的？** → 把保存的 301 组参数逐帧回放（`task4_replay.png`）。

## 目录结构

```
project2-visualization-student/
├── main.py               # 课程提供：数据 → 划分 → 训练 → 调用绘图 → 存图（不要改接口）
├── tasks.py              # 本仓库的核心：四个绘图函数
├── task4_replay.py       # Task 4 自选图：学习回放（独立运行）
├── data/
│   ├── learning_states.npz   # 301 组历史 (W, b)，形状 (301,2,3) 与 (301,3)
│   └── learning_history.csv  # 301 行训练/验证准确率
├── outputs/              # 运行后生成的 PNG
├── task-sources/         # 课程讲义 PDF（Task 1–4，未随仓库分发）
├── requirements.txt
└── README.md
```

## 快速开始

```bash
# 1) 建环境（Python 3.10+，实测 3.12）
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 2) 装依赖
pip install -r requirements.txt

# 3) 生成六张要求的图
python main.py
#    输出到 outputs/：logistic_regions、logistic_probabilities、
#    forest_regions、forest_probabilities、boundary_3d、probability_3d

# 4) 生成自选的第七张图
python task4_replay.py          # outputs/task4_replay.png

# 5) 检查是否全部完成
python main.py --completed      # 若仍有未实现的绘图调用，退出码为 1
```

> 若 `pip install` 卡在 index 请求，换镜像：
> `pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple`

## 四道题在做什么

### Task 1 · 二维决策区域与概率图

`main.py` 在 `[x₃ 花瓣长, x₄ 花瓣宽]` 上铺 120 × 160 网格，标准化后预测，得到 `region` 与 `probabilities`。

- `plot_regions`：用 `ListedColormap` + `BoundaryNorm` 把整数类别渲染成三块柔和色块（`contourf`），再用 `scatter` 叠上 150 朵真实观测。类别边界用 `contour` 画出。
- `plot_probabilities`：三张面板共用 **0–1 固定色标**，否则换数据集时色标会自动拉伸、失去可比性；每个面板画一条 0.5 等值线。

### Task 2 · 三维决策平面

这里**不预测**，而是解方程：模型在 `s = 0` 处换类，

```
s = w₂x₂ + w₃x₃ + w₄x₄ + b = 0   →   x₄ = −(w₂x₂ + w₃x₃ + b) / w₄
```

在 `(x₂, x₃)` 网格上算出 `x₄`，`plot_surface` 得到平面。自检方式：在平面两侧各偏移 0.15 cm，交给 `model.predict`，两侧应判成不同类别；若相同，说明平面画反了或系数取错。

### Task 3 · 三维概率场与等值面

在三维空间布稀疏探针（5 × 7 × 5），用 `predict_proba` 取 `P(virginica)` 染色。

散点太密会糊成一片，因此对每一列 `(x₂, x₃)` **沿 `x₄` 二分求根**，找出 `q = 0.5` 的高度，连成一张**等值面**。这个方法对随机森林同样适用——森林没有系数可解，只能这样找面。

### Task 4 · 学习回放（自选）

`data/learning_states.npz` 存着 301 个 epoch 的 `(W, b)`。不做任何重训练，直接把它们翻译成决策区域：挑 6 个关键 epoch（0 / 5 / 15 / 50 / 150 / 300）印成 2×3 的画面，再配一条训练/验证准确率曲线，标出这六帧的位置。

## 结果与观察

| | 数值 |
|---|---|
| 逻辑回归 / 随机森林（45 朵留出） | 91.1 % / 95.6 % |
| A 点 (5.0, 1.2) 的三类概率 | LR `0.013 / 0.847 / 0.140`；RF `0.000 / 0.380 / 0.620` |
| 外推点 (6.5, 0.3) | LR `0.969` versicolor；RF `0.450` setosa；最近训练花 1.48 cm |
| 三维平面（100 朵训练样本） | 97 / 100 分对，9 朵 \|s\| < 0.5 |
| 三维探针 / 贴边界面 | 1815 个探针，152 个 \|q − 0.5\| < 0.12 |
| 等值面自检 (3.0, 5.0) | x₄ = 1.5698（与解方程结果一致） |
| 回放验证准确率 | epoch 0/5/15/50/150/300 → 26.7 / 64.4 / 68.9 / 77.8 / 95.6 / **91.1** |

三个值得注意的现象：

1. **逻辑回归与随机森林在 A 点给出相反结论**（versicolor vs virginica）。A 位于两类重叠带，森林的整片叶子被"多数是 virginica"的样本拉走。
2. **森林在右下角外推区给出"假 setosa"**。该处没有训练样本（最近的一朵也在 1.48 cm 外），颜色只反映模型行为，不代表可靠预测。
3. **验证集在 150 轮后开始退化**（95.6 → 91.1），训练集仍在上升（97.1）。这个"该早停"的信号只存在于时间维度，最终状态的图看不到。

## 可复现性说明

- 划分：`train_test_split(test_size=0.3, stratify=y, random_state=42)` → 105 训练 / 45 留出。
- 标准化：`StandardScaler` **只用训练行** `fit`，留出行与探针复用同一套参数。
- 二维比较的准确率来自**留出集**；三维平面与回放的数字来自**全部 100 朵二类样本**（无划分）。两者评估条件不同，不可直接比较。
- 三维部分的模型用**原始厘米**拟合；二维部分在标准化空间拟合、绘图时仍用厘米标注。

## 环境

- Python 3.12（3.10+ 亦可）
- numpy ≥ 1.26，matplotlib ≥ 3.6，scikit-learn ≥ 1.3，Pillow ≥ 10
- 无需 GPU，全套图在数秒内生成

## 数据与素材

`main.py`、`data/`、`task-sources/` 来自课程（深圳大学 Python 程序设计 Project 5）。`tasks.py`、`task4_replay.py` 中的绘图实现为本仓库新增内容。
