"""
부록용 VPA 표: 모델 x 차원별 total adjusted R² [95% CI]와 전체 모형의 표준화 계수 β [95% CI] (레퍼런스 4개).
그림(draw_vpa)에서는 total과 β를 끄고 고유 R²만 보이므로, 이 두 값은 여기 표로 보고함.

입력 (먼저 만들어져 있어야 함)
  Prefix-step: results/stats/prefix_2x2/prefix_2x2_metrics.csv   (analysis/prefix_2x2.py)
  End-step:    results/stats/vpa/vpa_endstep_vanilla.csv          (analysis/endstep_vpa_analysis.py)
출력
  results/stats/prefix_2x2/prefix_2x2_vpa_table.csv  pooled VPA와 시나리오 동일 가중 VPA x 4모델 x 2차원
  results/stats/vpa/vpa_endstep_vanilla_table.csv    10모델 x 2차원
  각 셀 형식: "0.60 [0.52, 0.70]". 정의되지 않는 값(예: within belief의 TrueBelief - 시나리오 안에서 상수)은 "—".
  같은 값의 숫자 열(_est, _lo, _hi)을 담은 *_numeric.csv도 함께 저장.

사용 예)  python analysis/vpa_tables.py
"""
import os
import argparse
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REFS = ["btom", "truebelief", "nocost", "motionheuristic"]
REF_NAMES = {"btom": "BToM", "truebelief": "TrueBelief", "nocost": "NoCost", "motionheuristic": "MotionHeuristic"}
VARIANTS = {"vpa": "all judgments pooled", "evpa": "equal scenario weights"}   # 보고하는 변형 (2026-12-07)
PREFIX_ORDER = ["Opus", "Sonnet", "Gemini-Pro", "Gemini-Flash"]
END_ORDER = ["GPT-4o", "GPT-o4-mini", "Gemini-2.5-Flash", "DeepSeek-V3.2", "Claude-4.6-Sonnet", "DeepSeek-R1",
             "GPT-5.4", "Gemini-2.5-Pro", "DeepSeek-V4-Pro", "Claude-4.6-Opus"]


def fmt(est, lo, hi):
    if est is None or not np.isfinite(est):
        return "—"
    return f"{est:.2f} [{lo:.2f}, {hi:.2f}]"


def build(rows):
    """rows: dict 목록 (keys: 식별 열 + term(total / beta_<ref>), est, lo, hi) -> (서식 표, 숫자 표)."""
    df = pd.DataFrame(rows)
    ids = [c for c in df.columns if c not in ("term", "est", "lo", "hi")]
    terms = ["total"] + [f"beta_{r}" for r in REFS]
    label = {"total": "Total adj. R²", **{f"beta_{r}": f"β {REF_NAMES[r]}" for r in REFS}}
    fmt_rows, num_rows = [], []
    for key, g in df.groupby(ids, sort=False):
        key = dict(zip(ids, key if isinstance(key, tuple) else (key,)))
        g = g.set_index("term")
        fr, nr = dict(key), dict(key)
        for t in terms:
            e, lo, hi = (g.loc[t, ["est", "lo", "hi"]].tolist() if t in g.index else (np.nan,) * 3)
            fr[label[t]] = fmt(e, lo, hi)
            nr.update({f"{label[t]}_est": e, f"{label[t]}_lo": lo, f"{label[t]}_hi": hi})
        fmt_rows.append(fr)
        num_rows.append(nr)
    return pd.DataFrame(fmt_rows), pd.DataFrame(num_rows)


def prefix_table(path):
    m = pd.read_csv(path)
    rows = []
    for var, vname in VARIANTS.items():
        for model in PREFIX_ORDER:
            mm = m[m.model == model]
            if mm.empty:
                continue
            fam, tier = mm.family.iloc[0], mm.tier.iloc[0]
            for dim in ("desire", "belief"):
                for t in ["total"] + [f"beta_{r}" for r in REFS]:
                    s = mm[mm.metric == f"{dim}_{var}_{t}"]
                    if s.empty:
                        continue
                    rows.append(dict(variant=vname, model=model, family=fam, tier=tier, dimension=dim.capitalize(),
                                     term=t, est=s.value.iloc[0], lo=s.ci_low.iloc[0], hi=s.ci_high.iloc[0]))
    return build(rows)


def endstep_table(path):
    e = pd.read_csv(path)
    e = e[e.term.isin(["total"] + [f"beta_{r}" for r in REFS])]
    order = [r for r in END_ORDER if r in set(e.row)] + [r for r in e.row.unique() if r not in END_ORDER]
    rows = []
    for model in order:
        for dim in ("Desire", "Belief"):
            for _, s in e[(e.row == model) & (e.dimension == dim)].iterrows():
                rows.append(dict(model=model, dimension=dim, term=s.term, est=s.estimate, lo=s.ci_low, hi=s.ci_high))
    return build(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix_metrics", default=os.path.join(ROOT, "results/stats/prefix_2x2/prefix_2x2_metrics.csv"))
    ap.add_argument("--endstep_csv", default=os.path.join(ROOT, "results/stats/vpa/vpa_endstep_vanilla.csv"))
    args = ap.parse_args()
    for src, fn in ((args.prefix_metrics, prefix_table), (args.endstep_csv, endstep_table)):
        if not os.path.exists(src):
            print(f"⚠️  없음, 건너뜀: {src}")
            continue
        tab, num = fn(src)
        base = os.path.splitext(src)[0].replace("_metrics", "_vpa") + "_table"
        tab.to_csv(base + ".csv", index=False, encoding="utf-8-sig")
        num.to_csv(base + "_numeric.csv", index=False)
        print(f"💾 {base}.csv ({len(tab)} rows)")
        with pd.option_context("display.width", 250, "display.max_columns", 20):
            print(tab.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
