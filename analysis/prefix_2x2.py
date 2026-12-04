"""
Prefix-step 2x2 비교 (계열 x 성능): Claude Opus / Sonnet, Gemini 2.5 Pro / Flash.

Hindsight 모델 없이 (교수님 결정) BToM과 대안 레퍼런스 3개(TrueBelief, NoCost, MotionHeuristic)만 사용.
모든 모델에 같은 시나리오 리샘플을 적용 (paired scenario bootstrap, 층화 없음) -> 모델 간 차이와 2x2 대비의 CI.

지표 (모델별; belief = 실행 평균 후 확률 정규화, desire = 원점수)
  level_r      : 단계별 판단(시나리오 x 스텝 x 옵션 pooled)과 BToM의 Pearson r
  rm_r         : 시나리오 내 평균을 뺀 뒤의 r (궤적 안에서의 변화가 BToM과 같은 모양인지), 옵션 평균
  update_r     : 연속 스텝 변화 Δ_t의 r (언제, 어느 방향으로 판단을 바꾸는지)
  vpa_unique_* : BToM / TrueBelief / NoCost / MotionHeuristic 고유 adjusted R² (0으로 자르지 않음), vpa_total
                 (원점수: 시나리오 간 차이 포함)
  update_gain  : ΔLLM을 ΔBToM에 원점 회귀한 기울기 (1 = BToM만큼 갱신, <1 = 덜 갱신)
  update_ratio : 평균 |ΔLLM| / 평균 |ΔBToM| (방향과 무관한 움직임의 총량)
  bvpa_*       : 시나리오 수준 VPA (시나리오 x 옵션 평균, End-step VPA와 같은 결) — 본문용
  amplification: (within gap) − (final-vs-human gap), 계열별 (contrasts 파일)
  wvpa_*       : 같은 VPA를 시나리오 내 평균을 뺀 값으로 (within-trajectory). TrueBelief belief는 시나리오 안에서
                 상수라 정의되지 않음(NaN). 단계별 변화를 무엇이 설명하는지를 보려면 이쪽
  mae          : |LLM − BToM| 평균 (시나리오 평균 후 평균)
  final_human_r: 마지막 스텝(전체 궤적)의 판단과 사람 End-step 판단의 r (pooled 3 옵션)
  final_btom_r : 마지막 스텝과 BToM End-step의 r
대비 (better − worse)
  gap_Claude = Opus − Sonnet,  gap_Gemini = Pro − Flash,  gap_mean = 두 gap 평균 (성능 주효과)
  family     = (Opus + Sonnet)/2 − (Pro + Flash)/2,  interaction = gap_Claude − gap_Gemini

사용 예)
  python analysis/prefix_2x2.py --out_dir results/stats/prefix_2x2 \\
     --runs "Opus|Claude|better|results/claude-opus-4-6/vanilla/prefixstep/thinking_off" \\
            "Sonnet|Claude|worse|results/claude-sonnet-4-6/vanilla/prefixstep/thinking_off" \\
            "Gemini-Pro|Gemini|better|results/gemini-2.5-pro/vanilla/prefixstep" \\
            "Gemini-Flash|Gemini|worse|results/gemini-2.5-flash/vanilla/prefixstep"
"""
import os
import sys
import argparse
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "src"), os.path.join(ROOT, "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)
warnings.filterwarnings("ignore")

from analysis.compare_stepwise_bootstrap import (load_rows, row_table, ref_arrays, subject_array, aggregate,
                                                 _adj_r2, COLS)
from src.prepare_everystep import load_reference_everystep
from src.config import get_group_indices, HUMAN_PKL_PATH

REFS = ["btom", "truebelief", "nocost", "motionheuristic"]
REF_NAMES = {"btom": "BToM", "truebelief": "TrueBelief", "nocost": "NoCost", "motionheuristic": "MotionHeuristic"}
SL = {"desire": slice(0, 3), "belief": slice(3, 6)}
C_BETTER, C_WORSE = "#60A917", "#D80073"


def resolve(path):
    """subject_*.csv가 하위 폴더 하나(thinking_off 등)에만 있으면 그 폴더."""
    import glob
    if os.path.isdir(path) and not glob.glob(os.path.join(path, "subject_*.csv")):
        subs = [d for d in sorted(os.listdir(path)) if glob.glob(os.path.join(path, d, "subject_*.csv"))]
        if len(subs) == 1:
            return os.path.join(path, subs[0])
    return path


class Data:
    def __init__(self, rows, refs, human):
        self.rows = rows
        self.refs = refs
        sc = rows["scenario_id"].to_numpy()
        self.scen_ids = sorted(np.unique(sc))
        pos = {s: i for i, s in enumerate(self.scen_ids)}
        self.sidx = np.array([pos[s] for s in sc])
        self.n_s = len(self.scen_ids)
        ts = rows["time_step"].to_numpy()
        # 이전 스텝 행 (같은 시나리오), 마지막 스텝 행
        self.prev = np.full(len(rows), -1)
        same = np.r_[False, sc[1:] == sc[:-1]]
        self.prev[same] = np.where(same)[0] - 1
        self.last = np.r_[sc[1:] != sc[:-1], True]
        # 사람 End-step (시나리오 순서대로, 행 = 시나리오, 열 = COLS)
        h = np.column_stack([human["des_inf_mean"].T, human["bel_inf_mean_norm"].T])   # (78, 6)
        self.human = h[np.array(self.scen_ids) - 1]
        self.btom_last = refs["btom"][self.last]

    def _center(self, x, w):
        cnt = np.bincount(self.sidx, minlength=self.n_s)
        mean = np.bincount(self.sidx, weights=x, minlength=self.n_s) / np.maximum(cnt, 1)
        return x - mean[self.sidx]

    @staticmethod
    def _wr(x, y, w):
        ok = ~np.isnan(x) & ~np.isnan(y) & (w > 0)
        x, y, w = x[ok], y[ok], w[ok]
        mx, my = np.average(x, weights=w), np.average(y, weights=w)
        cov = np.sum(w * (x - mx) * (y - my))
        return cov / np.sqrt(np.sum(w * (x - mx) ** 2) * np.sum(w * (y - my) ** 2))

    def metrics(self, agg, sw):
        rw = sw[self.sidx].astype(float)
        out = {}
        btom = self.refs["btom"]
        has_prev = self.prev >= 0
        for score, sl in SL.items():
            y, b = agg[:, sl], btom[:, sl]
            W = np.repeat(rw[:, None], 3, axis=1)
            out[f"{score}_level_r"] = self._wr(y.ravel(), b.ravel(), W.ravel())
            rms = [self._wr(self._center(y[:, j], rw), self._center(b[:, j], rw), rw) for j in range(3)]
            out[f"{score}_rm_r"] = float(np.mean(rms))
            dy = y[has_prev] - y[self.prev[has_prev]]
            db = b[has_prev] - b[self.prev[has_prev]]
            out[f"{score}_update_r"] = self._wr(dy.ravel(), db.ravel(), W[has_prev].ravel())
            # update 크기: gain = ΔLLM을 ΔBToM에 원점 회귀한 기울기 (방향이 맞는 만큼의 크기, 1 = BToM만큼),
            #              ratio = 평균 |ΔLLM| / 평균 |ΔBToM| (방향과 무관한 움직임의 총량)
            wu = W[has_prev].ravel()
            out[f"{score}_update_gain"] = np.sum(wu * dy.ravel() * db.ravel()) / np.sum(wu * db.ravel() ** 2)
            out[f"{score}_update_ratio"] = np.sum(wu * np.abs(dy).ravel()) / np.sum(wu * np.abs(db).ravel())
            err = np.abs(y - b).mean(axis=1)
            e_sc = np.bincount(self.sidx, weights=err, minlength=self.n_s) / np.bincount(self.sidx, minlength=self.n_s)
            out[f"{score}_mae"] = np.average(e_sc, weights=sw) if sw.sum() > 0 else np.nan
            # VPA (행 복제 = 가중치)
            rep = np.repeat(np.arange(len(agg)), rw.astype(int))
            yy = agg[rep][:, sl].ravel(order="F")
            X = np.column_stack([self.refs[r][rep][:, sl].ravel(order="F") for r in REFS])
            ok = ~np.isnan(yy) & ~np.isnan(X).any(axis=1)
            yy, X = yy[ok], X[ok]
            keep = X.std(axis=0) > 1e-9
            names = [r for r, k in zip(REFS, keep) if k]
            yz = (yy - yy.mean()) / yy.std()
            Xz = (X[:, keep] - X[:, keep].mean(axis=0)) / X[:, keep].std(axis=0)
            full, beta = _adj_r2(yz, Xz, return_beta=True)
            out[f"{score}_vpa_total"] = full
            for r_, b_ in zip(names, beta):          # 전체 모형의 표준화 계수 β
                out[f"{score}_vpa_beta_{r_}"] = b_
            for i, r in enumerate(names):
                out[f"{score}_vpa_unique_{r}"] = full - _adj_r2(yz, np.delete(Xz, i, axis=1))
            # VPA (시나리오 내 평균 제거 = within-trajectory). 시나리오 안에서 상수인 레퍼런스(TrueBelief belief)는 빠짐
            yc = np.column_stack([self._center(agg[:, k], rw) for k in range(sl.start, sl.stop)])[rep].ravel(order="F")
            Xc = np.column_stack([np.column_stack([self._center(self.refs[r][:, k], rw) for k in range(sl.start, sl.stop)])
                                  [rep].ravel(order="F") for r in REFS])
            ok = ~np.isnan(yc) & ~np.isnan(Xc).any(axis=1)
            yc, Xc = yc[ok], Xc[ok]
            keep = Xc.std(axis=0) > 1e-6
            names = [r for r, k in zip(REFS, keep) if k]
            yz = (yc - yc.mean()) / yc.std()
            Xz = (Xc[:, keep] - Xc[:, keep].mean(axis=0)) / Xc[:, keep].std(axis=0)
            full, beta = _adj_r2(yz, Xz, return_beta=True)
            out[f"{score}_wvpa_total"] = full
            for r_, b_ in zip(names, beta):          # 전체 모형의 표준화 계수 β
                out[f"{score}_wvpa_beta_{r_}"] = b_
            for r in REFS:
                out[f"{score}_wvpa_unique_{r}"] = np.nan
            for i, r in enumerate(names):
                out[f"{score}_wvpa_unique_{r}"] = full - _adj_r2(yz, np.delete(Xz, i, axis=1))
            # VPA (시나리오 수준 = 시나리오 x 옵션 평균, End-step VPA와 같은 결). 시나리오 가중치 = 리샘플 횟수
            cnt = np.bincount(self.sidx, minlength=self.n_s)
            def smean(v):
                return np.bincount(self.sidx, weights=v, minlength=self.n_s) / np.maximum(cnt, 1)
            srep = np.repeat(np.arange(self.n_s), sw.astype(int))
            yb = np.concatenate([smean(agg[:, k])[srep] for k in range(sl.start, sl.stop)])
            Xb = np.column_stack([np.concatenate([smean(self.refs[r][:, k])[srep] for k in range(sl.start, sl.stop)])
                                  for r in REFS])
            keep = Xb.std(axis=0) > 1e-9
            names = [r for r, k in zip(REFS, keep) if k]
            yz = (yb - yb.mean()) / yb.std()
            Xz = (Xb[:, keep] - Xb[:, keep].mean(axis=0)) / Xb[:, keep].std(axis=0)
            full, beta = _adj_r2(yz, Xz, return_beta=True)
            out[f"{score}_bvpa_total"] = full
            for r_, b_ in zip(names, beta):          # 전체 모형의 표준화 계수 β
                out[f"{score}_bvpa_beta_{r_}"] = b_
            for i, r in enumerate(names):
                out[f"{score}_bvpa_unique_{r}"] = full - _adj_r2(yz, np.delete(Xz, i, axis=1))
            # 마지막 스텝 vs 사람 / BToM End-step
            fl = agg[self.last][:, sl]
            Ws = np.repeat(sw[:, None].astype(float), 3, axis=1).ravel()
            out[f"{score}_final_human_r"] = self._wr(fl.ravel(), self.human[:, sl].ravel(), Ws)
            out[f"{score}_final_btom_r"] = self._wr(fl.ravel(), self.btom_last[:, sl].ravel(), Ws)
        return out


def contrasts(m, models):
    """m: {label: metrics dict}. models: [(label, family, tier)]"""
    fam = {}
    for lab, f, t in models:
        fam.setdefault(f, {})[t] = lab
    out = {}
    keys = m[models[0][0]].keys()
    fams = list(fam)
    for k in keys:
        gaps = {}
        for f in fams:
            gaps[f] = m[fam[f]["better"]][k] - m[fam[f]["worse"]][k]
            out[(k, f"gap_{f}")] = gaps[f]
        out[(k, "gap_mean")] = np.mean(list(gaps.values()))
        if len(fams) == 2:
            a, b = fams
            out[(k, f"family_{a}-{b}")] = (np.mean([m[fam[a][t]][k] for t in ("better", "worse")])
                                           - np.mean([m[fam[b][t]][k] for t in ("better", "worse")]))
            out[(k, "interaction")] = gaps[a] - gaps[b]
    # 차이의 증폭: (Within-trajectory gap) − (Final vs Human gap). 양수 = 궤적에서 Better/Worse 차이가 더 큼
    for score in ("desire", "belief"):
        for f in fams:
            g = {k: m[fam[f]["better"]][f"{score}_{k}"] - m[fam[f]["worse"]][f"{score}_{k}"]
                 for k in ("rm_r", "final_human_r")}
            out[(f"{score}_amplification", f"gap_{f}")] = g["rm_r"] - g["final_human_r"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help='"label|family|better/worse|path"')
    ap.add_argument("--groups", default="1,2,3,4,5,6,7")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    models, paths = [], []
    for spec in args.runs:
        lab, fam, tier, path = spec.split("|")
        models.append((lab, fam, tier))
        paths.append(resolve(path))
    groups = [int(g) for g in args.groups.split(",")]
    gl = get_group_indices(include_irrational=False)          # 그룹 1..7, 1-based 시나리오 id
    scen = sorted(s for gi, g in enumerate(gl, start=1) if gi in groups for s in g)

    dfs = {lab: load_rows(p) for (lab, _, _), p in zip(models, paths)}
    common = set(scen)
    for lab, d in dfs.items():
        common &= set(d["scenario_id"].unique())
    scen = sorted(common)
    rows = row_table(scen)
    refs = ref_arrays(rows, {r: load_reference_everystep(r) for r in REFS})
    human = pickle.load(open(os.path.join(ROOT, HUMAN_PKL_PATH), "rb"))
    data = Data(rows, refs, human)
    aggs, nsub = {}, {}
    for lab, d in dfs.items():
        arr, subs = subject_array(d, rows)
        aggs[lab] = aggregate(arr)
        nsub[lab] = len(subs)
    print(f"scenarios: {data.n_s}, rows: {len(rows)}, runs: {nsub}")

    ones = np.ones(data.n_s)
    point = {lab: data.metrics(aggs[lab], ones) for lab in aggs}
    pc = contrasts(point, models)
    rng = np.random.default_rng(args.seed)
    boots, bc = {lab: [] for lab in aggs}, []
    for b in range(args.n_boot):
        sw = np.bincount(rng.integers(0, data.n_s, data.n_s), minlength=data.n_s).astype(float)
        mb = {lab: data.metrics(aggs[lab], sw) for lab in aggs}
        for lab in aggs:
            boots[lab].append(mb[lab])
        bc.append(contrasts(mb, models))

    rec = []
    for lab, fam, tier in models:
        bdf = pd.DataFrame(boots[lab])
        for k, v in point[lab].items():
            lo, hi = np.nanpercentile(bdf[k], [2.5, 97.5])
            rec.append(dict(model=lab, family=fam, tier=tier, n_runs=nsub[lab], metric=k, value=v, ci_low=lo, ci_high=hi))
    per_model = pd.DataFrame(rec)
    per_model.to_csv(os.path.join(args.out_dir, "prefix_2x2_metrics.csv"), index=False)

    crec = []
    bcdf = pd.DataFrame(bc)
    for (k, c), v in pc.items():
        col = bcdf[(k, c)]
        lo, hi = np.nanpercentile(col, [2.5, 97.5])
        p = 2 * min((col <= 0).mean(), (col >= 0).mean())
        crec.append(dict(metric=k, contrast=c, value=v, ci_low=lo, ci_high=hi, p_boot=min(p, 1.0)))
    con = pd.DataFrame(crec)
    con.to_csv(os.path.join(args.out_dir, "prefix_2x2_contrasts.csv"), index=False)

    # 요약 출력
    def fmt(r):
        return f"{r.value:.2f} [{r.ci_low:.2f}, {r.ci_high:.2f}]"
    show = [k for k in point[models[0][0]]]
    tab = per_model.assign(s=per_model.apply(fmt, axis=1)).pivot(index="metric", columns="model", values="s")
    tab = tab.loc[show, [m[0] for m in models]]
    print(tab.to_string())
    ctab = con.assign(s=con.apply(lambda r: fmt(r) + ("*" if r.p_boot < 0.05 else ""), axis=1)).pivot(
        index="metric", columns="contrast", values="s").loc[show + ["desire_amplification", "belief_amplification"]]
    print(ctab.to_string())
    tab.to_csv(os.path.join(args.out_dir, "prefix_2x2_metrics_table.csv"))
    ctab.to_csv(os.path.join(args.out_dir, "prefix_2x2_contrasts_table.csv"))

    plot_summary(per_model, models, os.path.join(args.out_dir, "prefix_2x2_summary.png"), con=con)
    plot_summary(per_model, models, os.path.join(args.out_dir, "prefix_2x2_summary_with_update.png"), with_update=True)
    plot_vpa_rows(per_model, models, os.path.join(args.out_dir, "prefix_2x2_vpa.png"), "vpa",
                  xmax=0.4)                   # Fig 6b: 최대 CI 상단 0.33 -> 축 0.4까지
    plot_vpa_rows(per_model, models, os.path.join(args.out_dir, "prefix_2x2_vpa_scenario_rows.png"), "bvpa")
    plot_vpa(per_model, models, os.path.join(args.out_dir, "prefix_2x2_vpa_paired.png"), "vpa",
             "Prefix-step VPA, raw values")
    plot_vpa_dumbbell(per_model, con, models, os.path.join(args.out_dir, "prefix_2x2_vpa_dumbbell.png"), "vpa")
    plot_vpa_dumbbell(per_model, con, models, os.path.join(args.out_dir, "prefix_2x2_vpa_scenario_dumbbell.png"), "bvpa")
    plot_vpa(per_model, models, os.path.join(args.out_dir, "prefix_2x2_vpa_within.png"), "wvpa",
             "Prefix-step VPA, within-trajectory (scenario means removed)")
    plot_vpa(per_model, models, os.path.join(args.out_dir, "prefix_2x2_vpa_scenario.png"), "bvpa",
             "Prefix-step VPA, scenario-level response patterns (scenario × option means)")


def _dot_panel(ax, per_model, models, metric, ylim=None):
    fams = list(dict.fromkeys(f for _, f, _ in models))
    for i, f in enumerate(fams):
        for tier, dx in (("better", -0.15), ("worse", 0.15)):
            lab = [m for m, ff, t in models if ff == f and t == tier][0]
            r = per_model[(per_model.model == lab) & (per_model.metric == metric)].iloc[0]
            c = C_BETTER if tier == "better" else C_WORSE
            ax.errorbar(i + dx, r.value, yerr=[[r.value - r.ci_low], [r.ci_high - r.value]], fmt="o", color=c,
                        ms=10, capsize=4, lw=2, mec="white", mew=1.2, zorder=3)
            ax.text(i + dx + (0.09 if tier == "worse" else -0.09), r.value, f"{r.value:.2f}", fontsize=9,
                    va="center", ha="left" if tier == "worse" else "right", color="#333333")
    ax.set_xticks(range(len(fams)))
    ax.set_xticklabels(fams, fontsize=11)
    ax.set_xlim(-0.55, len(fams) - 0.4)
    if ylim:
        ax.set_ylim(*ylim)
    ax.tick_params(axis="y", labelsize=9.5)
    ax.grid(axis="y", color="#EEEEEE", lw=0.7, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


SUMMARY_COLS = [("final_human_r", "Final step\nvs Human"), ("rm_r", "Within-trajectory\nvs BToM")]
UPDATE_COL = ("update_r", "Step-to-step update\nvs BToM")


FAM_STYLE = {0: dict(color="#2F4B7C", marker="o"), 1: dict(color="#B5832F", marker="D")}


def _gap_panel(ax, con, models, score, cols):
    """계열별 Better − Worse 차이 (95% CI)를 지표 순서대로 잇는 선. 증폭(within − final) 유의하면 별표."""
    fams = list(dict.fromkeys(f for _, f, _ in models))
    xs = np.arange(len(cols))
    labels = []
    for i, f in enumerate(fams):
        st = FAM_STYLE[i]
        vals, los, his = [], [], []
        for k, _ in cols:
            r = con[(con.metric == f"{score}_{k}") & (con.contrast == f"gap_{f}")].iloc[0]
            vals.append(r.value); los.append(r.ci_low); his.append(r.ci_high)
        dx = -0.06 if i == 0 else 0.06
        ax.plot(xs + dx, vals, color=st["color"], lw=2.2, zorder=2)
        ax.errorbar(xs + dx, vals, yerr=[np.subtract(vals, los), np.subtract(his, vals)], fmt=st["marker"],
                    color=st["color"], ms=8, capsize=3, lw=1.6, mec="white", mew=1, zorder=3)
        a = con[(con.metric == f"{score}_amplification") & (con.contrast == f"gap_{f}")].iloc[0]
        sig = "*" if a.p_boot < 0.05 else ""
        labels.append([vals[-1], f"{f}  {a.value:+.2f}{sig}", st["color"]])
    labels.sort(key=lambda t: t[0])
    for j in range(1, len(labels)):                     # 겹치지 않게 최소 0.07 간격
        labels[j][0] = max(labels[j][0], labels[j - 1][0] + 0.07)
    for y, txt, c in labels:
        ax.text(xs[-1] + 0.14, y, txt, fontsize=9, va="center", color=c, fontweight="bold")
    ax.axhline(0, color="#333333", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([t.replace("\n", " ").replace(" vs ", "\nvs ") for _, t in cols], fontsize=9)
    ax.set_xlim(-0.35, len(cols) - 1 + 0.95)
    ax.set_ylim(-0.1, 0.65)
    ax.set_ylabel("Better − Worse (Δr, 95% CI)", fontsize=9.5)
    ax.tick_params(axis="y", labelsize=9)
    ax.grid(axis="y", color="#EEEEEE", lw=0.7, zorder=0)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)


def plot_summary(per_model, models, out, with_update=False, con=None):
    cols = SUMMARY_COLS + ([UPDATE_COL] if with_update else [])
    nc = len(cols)
    with_gap = con is not None and not with_update
    fig, axes = plt.subplots(2, nc + int(with_gap), figsize=(3.1 * nc + 1.0 + 3.4 * int(with_gap), 5.8),
                             squeeze=False, gridspec_kw={"width_ratios": [1] * nc + [1.15] * int(with_gap)})
    for r, score in enumerate(("desire", "belief")):          # desire 먼저 (논문 순서)
        for c, (k, t) in enumerate(cols):
            ax = axes[r, c]
            _dot_panel(ax, per_model, models, f"{score}_{k}", (0, 1))
            if c > 0:
                ax.set_yticklabels([])
            if r == 0:
                ax.set_title(t, fontsize=12.5, fontweight="bold", pad=10)
                ax.set_xticklabels([])
        if with_gap:
            _gap_panel(axes[r, nc], con, models, score, cols)
            if r == 0:
                axes[r, nc].set_title("Better − Worse gap", fontsize=12.5, fontweight="bold", pad=10)
                axes[r, nc].set_xticklabels([])
        axes[r, 0].set_ylabel("Pearson r (95% CI)", fontsize=10)
        axes[r, 0].annotate(score.capitalize(), xy=(0, 0.5), xycoords="axes fraction", xytext=(-62, 0),
                            textcoords="offset points", ha="right", va="center", rotation=90,
                            fontsize=15, fontweight="bold")
    import matplotlib.lines as mlines
    tl = {t: ", ".join(m for m, _, tt in models if tt == t) for t in ("better", "worse")}
    h = [mlines.Line2D([], [], color=C_BETTER, marker="o", ms=9, ls="None", label=f"Better ({tl['better']})"),
         mlines.Line2D([], [], color=C_WORSE, marker="o", ms=9, ls="None", label=f"Worse ({tl['worse']})")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=10,
               bbox_to_anchor=(0.36 if with_gap else 0.5, 0))
    if with_gap:
        fig.text(0.985, 0.018, "Gap panel label: (within gap) − (final gap), * = 95% CI excl. 0", ha="right",
                 va="bottom", fontsize=9, color="#444444")
    fig.tight_layout(rect=(0.03, 0.06, 1, 1), h_pad=1.2, w_pad=1.2)
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"✅ saved: {out}")


def plot_vpa(per_model, models, out, prefix="vpa", title=None, show_beta=False, show_total=False, label_all=False):
    """End-step VPA(vpa_plot.draw_vpa)와 같은 구성: 가로 막대, 행 = 계열, 열 = Desire / Belief.
    한 행 안에서 레퍼런스마다 Better(실선 테두리, 진한 채움)와 Worse(점선 테두리, 옅은 채움) 막대를 나란히.
    막대 끝 = 95% 시나리오 bootstrap CI, 숫자 = 고유 adj. R² (%; 기본은 각 모델의 최대 막대만).
    show_beta / show_total: 전체 모형 β와 total adj. R² 표시 (기본 끔; 수치는 metrics CSV에 있음).
    각 모델에서 고유 R²가 가장 큰 막대는 테두리를 굵게. 색은 End-step과 같은 COLOR_MAP."""
    from analysis.vpa_plot import COLOR_MAP, REF_NAMES as VREF
    from matplotlib.patches import Patch
    fams = list(dict.fromkeys(f for _, f, _ in models))
    tiers = {f: {t: lab for lab, ff, t in models if ff == f} for f in fams}
    dims = ["desire", "belief"]

    def get(lab, met):
        r = per_model[(per_model.model == lab) & (per_model.metric == met)]
        return (r.value.iloc[0], r.ci_low.iloc[0], r.ci_high.iloc[0]) if len(r) else (np.nan, np.nan, np.nan)

    hi_all = [get(lab, f"{d}_{prefix}_unique_{r}")[2] for lab, _, _ in models for d in dims for r in REFS]
    hi_all = [v for v in hi_all if np.isfinite(v)]
    xmax = max(0.5, max(hi_all) + 0.12) if hi_all else 0.5
    n_ref = len(REFS)
    bar_h, pair_gap, ref_gap = 0.062, 0.07, 0.24           # 얇은 막대; 레퍼런스 묶음 사이 여백 = ref_gap − 2·pair_gap
    row_h = n_ref * ref_gap + 0.25
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 1.0 + 3.0 * len(fams)))
    for d, (ax, dim) in enumerate(zip(axes, dims)):
        for fi, f in enumerate(fams):
            y_row = (len(fams) - 1 - fi) * row_h
            best = {}
            for t in ("better", "worse"):
                vals = {r: get(tiers[f][t], f"{dim}_{prefix}_unique_{r}")[0] for r in REFS}
                vals = {k: v for k, v in vals.items() if np.isfinite(v)}
                best[t] = max(vals, key=vals.get) if vals else None
            for j, r in enumerate(REFS):
                y_ref = y_row + ((n_ref - 1) / 2 - j) * ref_gap
                for t, off in (("better", pair_gap / 2), ("worse", -pair_gap / 2)):
                    lab = tiers[f][t]
                    e, lo, hi = get(lab, f"{dim}_{prefix}_unique_{r}")
                    y = y_ref + off
                    if not np.isfinite(e):
                        ax.text(0.005, y, "n/a", va="center", fontsize=7, color="#888888", style="italic")
                        continue
                    is_max = (r == best[t] and e > 0)
                    ax.barh(y, max(e, 0), height=bar_h, color=COLOR_MAP[r], alpha=0.95 if t == "better" else 0.38,
                            edgecolor="#222222", linewidth=1.4 if is_max else 0.8,
                            linestyle="-" if t == "better" else (0, (2.5, 1.5)), zorder=3)
                    xt = max(e, 0)
                    if np.isfinite(lo):
                        ax.plot([max(lo, 0), max(hi, 0)], [y, y], color="#222222", lw=0.8, zorder=4)
                        xt = max(xt, hi)
                    if is_max or (label_all and e >= 0.01):      # 기본: 각 모델의 최대 막대만 % 표시
                        ax.text(xt + 0.006, y, f"{e * 100:.1f}%", va="center", fontsize=8.2 if is_max else 7,
                                color="#000000" if is_max else "#333333")
                    bv = get(lab, f"{dim}_{prefix}_beta_{r}")[0]
                    if show_beta and np.isfinite(bv):
                        ax.text(1.02, y, f"β {bv:+.2f}", transform=ax.get_yaxis_transform(), va="center",
                                fontsize=7.4 if is_max else 6.8, color="#C0392B" if bv < 0 else ("#222222" if is_max else "#555555"))
            top = y_row + (n_ref / 2) * ref_gap + 0.02
            tb = get(tiers[f]["better"], f"{dim}_{prefix}_total")[0]
            tw = get(tiers[f]["worse"], f"{dim}_{prefix}_total")[0]
            if show_total:
                ax.text(xmax, top - 0.06, f"total adj. R²  {tiers[f]['better']} {tb:.2f} · {tiers[f]['worse']} {tw:.2f}",
                        ha="right", va="bottom", fontsize=7.5, color="#666666", style="italic")
            if fi < len(fams) - 1:
                ax.axhline(y_row - row_h / 2 + 0.02, color="#DDDDDD", lw=0.8)
        ax.set_ylim(-row_h / 2 - 0.02, (len(fams) - 0.5) * row_h)
        ax.set_xlim(0, xmax)
        ticks = np.arange(0, xmax + 1e-9, 0.1)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{v:.1f}" for v in ticks], fontsize=9)
        ax.grid(axis="x", linestyle="--", alpha=0.5)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.set_title(dim.capitalize(), fontsize=16, fontweight="bold", pad=10)
        ax.set_xlabel("Unique adjusted $R^2$", fontsize=12)
        if d == 0:
            ax.set_yticks([(len(fams) - 1 - fi) * row_h for fi in range(len(fams))])
            ax.set_yticklabels([f"{f}\n{tiers[f]['better']}\nvs {tiers[f]['worse']}" for f in fams], fontsize=11,
                               fontweight="bold", bbox=dict(boxstyle="round,pad=0.35", fc="#F2F2F2", ec="#999999"))
            ax.tick_params(axis="y", length=0, pad=10)
        else:
            ax.set_yticks([])
    h = [Patch(facecolor=COLOR_MAP[r], edgecolor="none", label=VREF[r]) for r in REFS]
    h += [Patch(facecolor="#AAAAAA", alpha=0.95, edgecolor="#222222", linewidth=1.2, label="Better (solid)"),
          Patch(facecolor="#AAAAAA", alpha=0.38, edgecolor="#222222", linewidth=1.2, linestyle=(0, (2.5, 1.5)),
                label="Worse (dashed)")]
    fig.tight_layout(rect=(0, 0.03, 1, 0.88))
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=len(h), fontsize=10, frameon=True,
               edgecolor="#CCCCCC")
    fig.text(0.5, 0.0, "bar = unique adjusted R² (95% scenario-bootstrap CI); dark outline and label = largest unique R² "
             "for that model", ha="center", fontsize=8, color="#666666")
    if title:
        fig.suptitle(title, fontsize=12, y=0.995)
    fig.savefig(out, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ saved: {out}")


def plot_vpa_dumbbell(per_model, con, models, out, prefix="vpa", title=None):
    """Better vs Worse 차이를 직접 보는 VPA 그림.
    각 차원마다 [dumbbell | Δ] 두 패널. dumbbell: 레퍼런스별 Better(채운 원) – Worse(빈 원)를 선으로 이음.
    Δ: Better − Worse 고유 adj. R² (paired 시나리오 bootstrap 95% CI, * = CI가 0 제외). 행 = 계열 × 레퍼런스."""
    from analysis.vpa_plot import COLOR_MAP, REF_NAMES as VREF
    fams = list(dict.fromkeys(f for _, f, _ in models))
    tiers = {f: {t: lab for lab, ff, t in models if ff == f} for f in fams}

    def get(lab, met):
        r = per_model[(per_model.model == lab) & (per_model.metric == met)]
        return (r.value.iloc[0], r.ci_low.iloc[0], r.ci_high.iloc[0]) if len(r) else (np.nan,) * 3

    def gap(f, met):
        r = con[(con.metric == met) & (con.contrast == f"gap_{f}")]
        return (r.value.iloc[0], r.ci_low.iloc[0], r.ci_high.iloc[0], r.p_boot.iloc[0]) if len(r) else (np.nan,) * 4

    ys, ylab, y = {}, [], 0.0
    for f in fams:
        for r in REFS:
            ys[(f, r)] = y
            ylab.append((y, VREF[r]))
            y -= 1
        y -= 0.8                                           # 계열 사이 여백
    fig = plt.figure(figsize=(13, 0.62 * len(ys) + 2.0))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.35, 0.75, 1.35, 0.75], wspace=0.12)
    for d, dim in enumerate(("desire", "belief")):
        ax, axd = fig.add_subplot(gs[0, 2 * d]), fig.add_subplot(gs[0, 2 * d + 1])
        for f in fams:
            for r in REFS:
                yy = ys[(f, r)]
                b = get(tiers[f]["better"], f"{dim}_{prefix}_unique_{r}")
                w = get(tiers[f]["worse"], f"{dim}_{prefix}_unique_{r}")
                if not (np.isfinite(b[0]) and np.isfinite(w[0])):
                    ax.text(0.005, yy, "n/a", va="center", fontsize=8, color="#888888", style="italic")
                    continue
                c = COLOR_MAP[r]
                ax.plot([w[0], b[0]], [yy, yy], color=c, lw=3, alpha=0.45, zorder=2, solid_capstyle="round")
                for (e, lo, hi), filled, dy in ((b, True, 0.13), (w, False, -0.13)):
                    ax.plot([lo, hi], [yy + dy] * 2, color=c, lw=1.0, alpha=0.8, zorder=2)
                    ax.plot(e, yy + dy, "o", ms=9, mfc=c if filled else "white", mec=c, mew=1.8, zorder=3)
                g = gap(f, f"{dim}_{prefix}_unique_{r}")
                col = c if g[3] < 0.05 else "#BBBBBB"
                axd.plot([g[1], g[2]], [yy, yy], color=col, lw=2, zorder=2)
                axd.plot(g[0], yy, "D", ms=7, color=col, mec="white", mew=0.8, zorder=3)
                axd.text(0.98, yy, f"{g[0]:+.2f}{'*' if g[3] < 0.05 else ''}", transform=axd.get_yaxis_transform(),
                         ha="right", va="center", fontsize=8.8 if g[3] < 0.05 else 8.2,
                         color="#111111" if g[3] < 0.05 else "#999999")
        for a in (ax, axd):
            for f in fams[1:]:
                a.axhline(ys[(f, REFS[0])] + 0.9, color="#DDDDDD", lw=0.8)
            a.set_ylim(min(ys.values()) - 0.7, 0.7)
            a.grid(axis="x", linestyle="--", alpha=0.5)
            for s_ in ("top", "right"):
                a.spines[s_].set_visible(False)
            a.set_yticks([])
        axd.axvline(0, color="#333333", lw=0.9)
        lim = max(abs(v) for f in fams for r in REFS
                  for v in gap(f, f"{dim}_{prefix}_unique_{r}")[1:3] if np.isfinite(v)) + 0.03
        axd.set_xlim(-lim, lim * 1.9)                      # 오른쪽에 Δ 숫자 자리
        ax.set_xlim(-0.01, max(0.3, ax.get_xlim()[1]))
        ax.set_xlabel("Unique adjusted $R^2$", fontsize=11)
        axd.set_xlabel("Better − Worse", fontsize=11)
        ax.set_title(dim.capitalize(), fontsize=15, fontweight="bold", loc="left", pad=10)
        axd.set_title("Δ (95% CI)", fontsize=10.5, pad=10)
        if d == 0:
            ax.set_yticks([v for v, _ in ylab])
            ax.set_yticklabels([t for _, t in ylab], fontsize=10)
            ax.tick_params(axis="y", length=0)
            for f in fams:
                top = ys[(f, REFS[0])]
                ax.annotate(f"{f}\n{tiers[f]['better']} ● vs {tiers[f]['worse']} ○", xy=(0, top + 0.55),
                            xycoords=("axes fraction", "data"), xytext=(-8, 0), textcoords="offset points",
                            ha="right", va="center", fontsize=10.5, fontweight="bold")
    import matplotlib.lines as mlines
    h = [mlines.Line2D([], [], marker="o", ls="None", ms=9, mfc="#777777", mec="#777777", label="Better"),
         mlines.Line2D([], [], marker="o", ls="None", ms=9, mfc="white", mec="#777777", mew=1.8, label="Worse"),
         mlines.Line2D([], [], marker="D", ls="None", ms=7, color="#777777", label="Δ, CI excl. 0 (*)"),
         mlines.Line2D([], [], marker="D", ls="None", ms=7, color="#BBBBBB", label="Δ, n.s.")]
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.0))
    if title:
        fig.suptitle(title, fontsize=12, y=1.04)
    fig.savefig(out, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ saved: {out}")


def plot_vpa_rows(per_model, models, out, prefix="vpa", order=None, title=None, xmax=None):
    """End-step VPA(vpa_plot.draw_vpa)와 같은 그림: 행 = 모델 하나씩 (기본 순서: 계열별 Better, Worse).
    Better / Worse 묶음 없음. 숫자 표시와 β / total 생략도 End-step과 같음."""
    from analysis.vpa_plot import draw_vpa
    names = {"Opus": "Claude-4.6-Opus", "Sonnet": "Claude-4.6-Sonnet",
             "Gemini-Pro": "Gemini-2.5-Pro", "Gemini-Flash": "Gemini-2.5-Flash"}
    if order is None:
        fams = list(dict.fromkeys(f for _, f, _ in models))
        order = [lab for f in fams for t in ("better", "worse") for lab, ff, tt in models if ff == f and tt == t]

    def tri(lab, met):
        r = per_model[(per_model.model == lab) & (per_model.metric == met)]
        return (r.value.iloc[0], r.ci_low.iloc[0], r.ci_high.iloc[0]) if len(r) else (np.nan,) * 3

    rows = []
    for lab in order:
        res = {}
        for dim, col in (("desire", "Desire"), ("belief", "Belief")):
            u = {r: tri(lab, f"{dim}_{prefix}_unique_{r}") for r in REFS}
            res[col] = {"total": tri(lab, f"{dim}_{prefix}_total"),
                        "unique": {r: v for r, v in u.items() if np.isfinite(v[0])},
                        "beta": {r: (tri(lab, f"{dim}_{prefix}_beta_{r}")[0], np.nan, np.nan) for r in REFS}}
        rows.append((names.get(lab, lab), res))
    hi = [v[2] for _, res in rows for r in res.values() for v in r["unique"].values() if np.isfinite(v[2])]
    strict = xmax is not None                # 직접 준 xmax는 그대로 씀 (draw_vpa의 자동 확장 끔)
    if xmax is None:                         # CI 상단을 덮는 가장 작은 0.1 단위
        xmax = max(0.3, np.ceil(max(hi) * 10 - 1e-9) / 10) if hi else 0.5
    draw_vpa(rows, out, predictors={"Desire": REFS, "Belief": REFS}, blocks=1, title=title, xmax=xmax,
             strict_xmax=strict, legend_refs=list(REFS))


if __name__ == "__main__":
    main()
