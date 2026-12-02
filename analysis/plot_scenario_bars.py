"""
시나리오 하나(또는 여러 개)의 지도 + desire / belief 막대그래프 (Baker et al., 2017 Fig. 2 형식).

파랑 = BToM (data/btom/btom_data.pkl; 원본 bar_plots1.m의 beta_ind = 5와 같은 값)
빨강 = 사람 평균 ± SE (data/human/human_data.pkl; desire = des_inf_mean, belief = bel_inf_mean_norm)
지도 = data/stimuli.mat (scenario{i}.world{world_ind}, path). 시나리오 1–54는 마지막 'finished' 상태를 뺌.
Desire 막대는 원본처럼 1을 바닥으로 그림 (축 1–7). 시나리오 55–78(중간에 멈춘 경로)은 끝점을 네모로 표시.

scenario.condition = [가능한 세계 집합(벽 형태), 실제 세계, 경로 번호]
  세계 1 = 위 오른쪽 자리에 L, 2 = M, 3 = 비어 있음
  예: 경로 11 = 시나리오 11, 22 (벽 오른쪽이 열림, 비합리적; Supp. Fig. 2), 46, 53 (벽이 막힘; 본문 Fig. 2C = 46)

사용 예)
  python analysis/plot_scenario_bars.py --scenarios 11 46 --out results/stats/scenario_bars/path11_scenarios_11_46.png
  python analysis/plot_scenario_bars.py --path 11 --out results/stats/scenario_bars/path11_all.png   # 경로 11인 시나리오 전부
"""
import os
import sys
import argparse
import pickle
import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.config import HUMAN_PKL_PATH, REFERENCE_PKL_DIR, STIMULI_MAT_PATH

C_MODEL, C_HUMAN = "#2E3192", "#A3201F"
GOAL_TEXT = ["K", "L", "M"]
MARK = {(1, 0): ">", (-1, 0): "<", (0, 1): "^", (0, -1): "v"}


def load_scenarios():
    m = sio.loadmat(os.path.join(ROOT, STIMULI_MAT_PATH), squeeze_me=True, struct_as_record=False)
    return m["scenario"]


def draw_map(ax, s, sid):
    worlds = np.atleast_1d(s.world)
    w = worlds[int(s.world_ind) - 1]
    W, H = [int(v) for v in np.atleast_1d(w.graph_sz)]
    ax.add_patch(Rectangle((0.5, 0.5), W, H, fill=False, lw=3, ec="black"))
    ox, oy = [int(v) for v in np.atleast_1d(w.obst_pose)]
    sw, sh = [int(v) for v in np.atleast_1d(w.obst_sz)]
    ax.add_patch(Rectangle((ox - 0.5, oy - 0.5), sw, sh, color="black"))
    for gi, g in enumerate(w.goal_pose):
        g = np.atleast_1d(g)
        if g.size == 0:
            continue
        gx, gy = int(g[0]), int(g[1])
        ax.add_patch(Rectangle((gx - 0.45, gy - 0.45), 0.9, 0.9, color="#F2E600", ec="#888800", lw=0.8, zorder=3))
        ax.text(gx, gy, GOAL_TEXT[gi], ha="center", va="center", fontsize=10, fontweight="bold", zorder=4)
    # 다른 세계에서만 트럭이 서는 자리(보이지 않는 자리)를 옅게 표시
    spots = {tuple(int(v) for v in np.atleast_1d(g)) for ww in worlds for g in ww.goal_pose if np.size(g)}
    shown = {tuple(int(v) for v in np.atleast_1d(g)) for g in w.goal_pose if np.size(g)}
    for (gx, gy) in spots - shown:
        ax.add_patch(Rectangle((gx - 0.45, gy - 0.45), 0.9, 0.9, fill=False, ec="#BBBBBB", lw=1, ls="--", zorder=3))
    p = np.atleast_1d(s.path).astype(int)
    if sid <= 54:
        p = p[:-1]                                         # 'finished' 상태 제거
    xs, ys = (p - 1) % W + 1, (p - 1) // W + 1
    for i in range(len(p) - 1):
        d = (int(np.sign(xs[i + 1] - xs[i])), int(np.sign(ys[i + 1] - ys[i])))
        if d in MARK:
            ax.plot(xs[i] + 0.5 * d[0], ys[i] + 0.5 * d[1], marker=MARK[d], color="black", ms=6.5, mfc="white",
                    mew=1.2, zorder=5)
    ax.plot(xs[0], ys[0], "o", color="black", ms=5, zorder=5)
    if sid > 54:                                           # 중간에 멈춘 경로: 끝점을 네모로 (원본 그림과 같음)
        ax.plot(xs[-1], ys[-1], "s", color="black", ms=7, zorder=6)
    ax.set_xlim(0.3, W + 0.7)
    ax.set_ylim(0.3, H + 0.7)
    ax.set_aspect("equal")
    ax.axis("off")


def bars(ax, model, human, se, labels, desire):
    x = np.arange(3)
    base = 1 if desire else 0
    w = 0.38
    ax.bar(x - w / 2, model - base, w, bottom=base, color=C_MODEL, label="BToM")
    ax.bar(x + w / 2, human - base, w, bottom=base, color=C_HUMAN, label="Human")
    ax.errorbar(x + w / 2, human, yerr=se, fmt="none", ecolor="black", elinewidth=1, capsize=2.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=13)
    ax.tick_params(axis="y", labelsize=12.5)
    if desire:
        ax.set_ylim(1, 7)
        ax.set_yticks([1, 4, 7])
        ax.set_ylabel("Utility", fontsize=14)
        ax.set_xlabel("Desire", fontsize=14)
    else:
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.5, 1])
        ax.set_yticklabels(["0", "0.5", "1"])
        ax.set_ylabel("Probability", fontsize=14)
        ax.set_xlabel("Belief", fontsize=14)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="*", type=int, default=None, help="시나리오 번호 (1–78)")
    ap.add_argument("--path", type=int, default=None, help="이 경로 번호를 쓰는 시나리오 전부")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sc = load_scenarios()
    ids = list(args.scenarios or [])
    if args.path is not None:
        ids += [i + 1 for i in range(len(sc)) if int(np.atleast_1d(sc[i].condition)[2]) == args.path]
    ids = sorted(set(ids), key=ids.index)
    if not ids:
        sys.exit("give --scenarios or --path")

    h = pickle.load(open(os.path.join(ROOT, HUMAN_PKL_PATH), "rb"))
    b = pickle.load(open(os.path.join(ROOT, REFERENCE_PKL_DIR, "btom", "btom_data.pkl"), "rb"))

    n = len(ids)
    fig = plt.figure(figsize=(4.0 * n, 3.6))           # 막대 패널이 가로가 조금 긴 직사각형이 되도록
    gs = fig.add_gridspec(2, 2 * n, height_ratios=[0.7, 1], hspace=0.18, wspace=0.8)
    for k, sid in enumerate(ids):
        s = sc[sid - 1]
        c = sid - 1
        cond = [int(v) for v in np.atleast_1d(s.condition)]
        axm = fig.add_subplot(gs[0, 2 * k:2 * k + 2])
        draw_map(axm, s, sid)
        tag = "irrational" if int(s.irrational) else "rational"
        axm.set_title(f"Scenario {sid} ({tag})\npath {cond[2]} · wall {cond[0]} · world {cond[1]}", fontsize=10)
        bars(fig.add_subplot(gs[1, 2 * k]), b["des_inf_mean"][:, c], h["des_inf_mean"][:, c], h["des_inf_se"][:, c],
             ["K", "L", "M"], True)
        bars(fig.add_subplot(gs[1, 2 * k + 1]), b["bel_inf_mean_norm"][:, c], h["bel_inf_mean_norm"][:, c],
             h["bel_inf_se"][:, c], ["L", "M", "N"], False)
        print(f"scenario {sid} cond {cond} {tag}")
        print(f"  desire  BToM {np.round(b['des_inf_mean'][:, c], 2)}  human {np.round(h['des_inf_mean'][:, c], 2)}"
              f" ± {np.round(h['des_inf_se'][:, c], 2)}")
        print(f"  belief  BToM {np.round(b['bel_inf_mean_norm'][:, c], 2)}  human {np.round(h['bel_inf_mean_norm'][:, c], 2)}"
              f" ± {np.round(h['bel_inf_se'][:, c], 2)}")
    hd = [Rectangle((0, 0), 1, 1, color=C_MODEL), Rectangle((0, 0), 1, 1, color=C_HUMAN)]
    fig.legend(hd, ["BToM", "Human (mean ± SE)"], loc="lower center", ncol=2, frameon=False, fontsize=12,
               bbox_to_anchor=(0.5, -0.22))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ saved: {args.out}")


if __name__ == "__main__":
    main()
