from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(exist_ok=True)
PNG_PATH = OUT_DIR / "fedsimgh_hist_framework_cn.png"
SVG_PATH = OUT_DIR / "fedsimgh_hist_framework_cn.svg"

FONT = FontProperties(fname=r"C:\Windows\Fonts\msyh.ttc")
FONT_BOLD = FontProperties(fname=r"C:\Windows\Fonts\msyhbd.ttc")
rcParams["axes.unicode_minus"] = False
rcParams["svg.fonttype"] = "none"


fig, ax = plt.subplots(figsize=(16, 10), dpi=220)
ax.set_xlim(0, 16)
ax.set_ylim(0, 10)
ax.axis("off")

border = "#4b6f87"
server_bg = "#eaf4fb"
client_bg = "#f4f7fb"
blue = "#5ba6d9"
blue2 = "#7bb9e5"
green = "#78b957"
orange = "#f08a28"
gray = "#d9d9d9"
dark = "#1d2b34"


def txt(x, y, s, fs=12, weight=False, color=dark, ha="center", va="center", wrap=True):
    ax.text(
        x,
        y,
        s,
        ha=ha,
        va=va,
        fontsize=fs,
        color=color,
        fontproperties=FONT_BOLD if weight else FONT,
        wrap=wrap,
    )


def round_box(x, y, w, h, text, fc, ec=border, lw=1.6, fs=12, weight=False, radius=0.08):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(box)
    txt(x + w / 2, y + h / 2, text, fs=fs, weight=weight)
    return box


def rect_box(x, y, w, h, text, fc, ec=border, lw=1.6, fs=12, weight=False, ls="solid"):
    box = Rectangle((x, y), w, h, linewidth=lw, edgecolor=ec, facecolor=fc, linestyle=ls)
    ax.add_patch(box)
    if text:
        txt(x + w / 2, y + h / 2, text, fs=fs, weight=weight)
    return box


def arrow(x1, y1, x2, y2, color=orange, lw=2.0, style="-|>", rad=0.0, ms=16):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle=style,
        mutation_scale=ms,
        linewidth=lw,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arr)
    return arr


# Title
txt(8, 9.65, "FedSimGH-Hist 方法框架", fs=22, weight=True)
txt(8, 9.28, "历史相似度引导的梯度协调联邦学习（无数据规模加权）", fs=13, color="#476070")
round_box(
    0.85,
    9.02,
    14.3,
    0.24,
    "关键超参数：tau 控制权重分化；lambda 控制历史记忆平滑；冲突阈值默认 cos < 0",
    "#ffffff",
    ec="#b7c9d6",
    fs=10,
    radius=0.08,
)

# Server area
server = Rectangle((0.35, 4.65), 15.3, 4.25, linewidth=1.8, edgecolor=border, facecolor=server_bg, linestyle="--")
ax.add_patch(server)
txt(8, 8.70, "服务器端聚合", fs=15, weight=True)
round_box(1.0, 8.20, 14.0, 0.40, "接收客户端模型更新：g_i = w_i(local) - w_t", gray, fs=12, weight=True, radius=0.15)

# Branch A
rect_box(0.75, 5.90, 6.65, 2.08, "", blue, ec=blue, lw=0)
txt(4.075, 7.78, "分支A：梯度冲突协调", fs=14, weight=True, color="white")
round_box(1.05, 7.24, 6.05, 0.38, "1. 计算成对方向相似度：cos(g_i, g_j)", "#eef7fd", fs=11, radius=0.12)
round_box(1.05, 6.74, 6.05, 0.38, "2. 若 cos(g_i, g_j) < 0，则判定方向冲突", "#eef7fd", fs=11, radius=0.12)
round_box(1.05, 6.24, 6.05, 0.38, "3. 正交投影去除冲突分量，得到投影更新 g_tilde_i", "#eef7fd", fs=10.5, radius=0.12)

# Branch B
rect_box(8.6, 5.90, 6.65, 2.08, "", blue2, ec=blue2, lw=0)
txt(11.925, 7.78, "分支B：历史相似度加权", fs=14, weight=True, color="white")
round_box(8.9, 7.24, 6.05, 0.34, "1. 归一化投影更新：u_i = g_tilde_i / (||g_tilde_i|| + eps)", "#eef7fd", fs=10.2, radius=0.12)
round_box(8.9, 6.83, 6.05, 0.34, "2. 构建共识方向：c = normalize(sum_i u_i)", "#eef7fd", fs=10.2, radius=0.12)
round_box(8.9, 6.42, 6.05, 0.34, "3. 当前一致性：s_i(t) = u_i^T c", "#eef7fd", fs=10.2, radius=0.12)
round_box(8.9, 6.01, 6.05, 0.34, "4. 历史记忆：h_i(t)=lambda*h_i(t-1)+(1-lambda)*s_i(t)", "#eef7fd", fs=9.7, radius=0.12)
round_box(13.10, 5.43, 1.85, 0.40, "历史一致性\n记忆 h_i", "#fff2cc", ec="#c9a33a", fs=10, radius=0.18)

# Aggregation
rect_box(0.75, 4.88, 14.5, 0.68, "", green, ec=green, lw=0)
txt(8, 5.32, "无数据规模依赖的历史相似度聚合（NoSize）", fs=14, weight=True, color="white")
txt(5.95, 5.03, "alpha_i = exp(tau*h_i) / sum_j exp(tau*h_j)", fs=11.5, color="white")
txt(10.9, 5.03, "G_t = sum_i alpha_i * g_tilde_i， w_{t+1} = w_t + G_t", fs=11.5, color="white")
round_box(0.95, 5.00, 2.45, 0.34, "不使用 n_i / sum n_j", "#e6e6e6", ec="#a0a0a0", fs=10, radius=0.13)
round_box(4.7, 4.25, 6.6, 0.36, "更新全局模型 w_{t+1}，并下发至各客户端", gray, fs=12, weight=True, radius=0.16)

# Arrows
arrow(8, 8.20, 4.08, 7.98)
arrow(8, 8.20, 11.93, 7.98)
arrow(7.4, 6.95, 8.6, 6.95, color=orange, lw=2.3, ms=16)
txt(8, 7.17, "投影后更新 g_tilde_i", fs=10.5, color="#9a4d00")
arrow(4.08, 5.90, 4.08, 5.58)
arrow(11.93, 5.90, 11.93, 5.58)
arrow(13.9, 6.01, 14.0, 5.84, color="#c9a33a", lw=1.7, ms=12)
arrow(13.10, 5.62, 12.65, 5.90, color="#c9a33a", lw=1.7, ms=12, rad=0.1)
arrow(8, 4.88, 8, 4.62)

# Clients
client_y = 0.45
client_h = 3.15
client_w = 4.6
client_xs = [0.75, 5.7, 10.65]
client_names = ["客户端 1", "客户端 i", "客户端 K"]
for x, name in zip(client_xs, client_names):
    outer = Rectangle((x, client_y), client_w, client_h, linewidth=1.6, edgecolor=border, facecolor=client_bg, linestyle="--")
    ax.add_patch(outer)
    txt(x + client_w / 2, client_y + client_h - 0.28, name, fs=13, weight=True)
    round_box(x + 0.25, client_y + 2.35, client_w - 0.5, 0.32, "接收全局模型 w_t", "#d9eaf7", fs=10.5, radius=0.12)
    round_box(x + 0.25, client_y + 1.90, client_w - 0.5, 0.32, "加载本地故障诊断数据 D_i", "#d9eaf7", fs=10.5, radius=0.12)
    rect_box(x + 0.35, client_y + 0.78, client_w - 0.7, 0.90, "1D-CNN 本地训练 E 轮\n特征提取 + 分类器", "#e8f3e4", ec="#76a96e", fs=10.5)
    round_box(x + 0.25, client_y + 0.28, client_w - 0.5, 0.32, "上传模型更新 g_i = w_i(local) - w_t", "#d9eaf7", fs=10.3, radius=0.12)

arrow(8, 4.25, 8, 3.60, color=orange, lw=2.0)
arrow(3.05, 3.60, 3.05, 4.65, color=orange, lw=1.8, style="<|-|>", ms=14)
arrow(8.0, 3.60, 8.0, 4.65, color=orange, lw=1.8, style="<|-|>", ms=14)
arrow(12.95, 3.60, 12.95, 4.65, color=orange, lw=1.8, style="<|-|>", ms=14)
txt(5.48, 2.05, "···", fs=24, color="#4d4d4d")
txt(10.47, 2.05, "···", fs=24, color="#4d4d4d")

fig.savefig(PNG_PATH, bbox_inches="tight", facecolor="white")
fig.savefig(SVG_PATH, bbox_inches="tight", facecolor="white")
plt.close(fig)

print(PNG_PATH)
print(SVG_PATH)
