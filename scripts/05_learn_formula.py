# ===========================================================================
# 05_learn_formula.py  —  learn the deployable 3-feature formula.
# Ported from the verified weights_pipeline_noutil.py.
#
#   score = sigmoid( b0 + b1*z(m_dist) + b2*z(swap_batt) + b3*z(people_wait) )
#
# Rule-based ideal label -> 1.5*IQR winsorize -> StandardScaler -> balanced
# Logistic Regression (+ XGBoost cross-check) -> weight shares + top-1 accuracy.
# Utilisation is not present anywhere.
#
# In : outputs/enriched.csv
# Out: outputs/{learned_weights.csv, model_params.json, station_scores_top10.csv,
#               model_validation.csv, formula_3feature.xlsx, weights_bar.png}
# ===========================================================================
import json, ast
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import config as C

OUT = C.OUTPUTS
FEATURES = ["m_dist", "swap_batt", "people_wait"]
MIN_SWAP_SHOW = 1; TOP_N = 10

_N = None
def ncols(row):
    global _N
    if _N is None:
        _N = max((int(c.split("_")[1]) for c in row.index if c.startswith("station_") and c.split("_")[1].isdigit()), default=10)
    return _N
def candidates(row):
    kms = str(row.stations_within_10km_km).split("|"); out = []
    for i in range(1, ncols(row) + 1):
        cell = row.get(f"station_{i}")
        if not isinstance(cell, str) or cell.strip() in ("{}", ""): continue
        try:
            (name, v), = ast.literal_eval(cell).items(); dist = float(kms[i-1])
        except (ValueError, SyntaxError, IndexError): continue
        nm, sw = name.strip(), int(v["swap"])
        if C.is_storage(nm, sw): continue          # drop warehouse/storage stations
        out.append((nm, dist, sw, int(v["wait"])))
    return out
def enr_candidates(row):
    return [(n, d, s, w) for n, d, s, w in candidates(row) if s >= MIN_SWAP_SHOW]
def pick_ideal(row):
    soc = float(row.soc_at_low_point); rng = C.MAX_RANGE(soc)
    cand = enr_candidates(row)
    if not cand: return ""
    feas = [c for c in cand if c[1] <= rng]
    if feas: return min(feas, key=lambda c: C.cost_3feature(c[1], c[3], c[2]))[0]
    return min(cand, key=lambda c: c[1])[0]
def iqr(s):
    q1, q3 = s.quantile(.25), s.quantile(.75); i = q3 - q1; return max(q1 - 1.5*i, 0.0), q3 + 1.5*i

def main():
    df = pd.read_csv(C.ENRICHED)
    ideal = df.apply(pick_ideal, axis=1)
    pd.DataFrame({"bms_id": df.bms_id, "soc_%": df.soc_at_low_point, "ideal_station": ideal,
        "ideal_dist_km": df.ideal_dist_km, "ideal_swap": df.ideal_swap, "ideal_wait": df.ideal_wait,
        "ideal_reason": df.ideal_reason}).to_csv(f"{OUT}/ideal_labels.csv", index=False)
    ideal_by = dict(zip(df.bms_id, ideal.str.strip().str.lower()))

    rows = []
    for _, r in df.iterrows():
        rng = C.MAX_RANGE(float(r.soc_at_low_point)); iv = ideal_by.get(r.bms_id, "")
        for n, d, s, w in enr_candidates(r):
            if d > rng: continue
            rows.append({"choice_id": r.bms_id, "station": n, "m_dist": float(d),
                         "swap_batt": int(s), "people_wait": int(w), "chosen": int(n.strip().lower() == iv)})
    fs = pd.DataFrame(rows); ok = fs.groupby("choice_id").chosen.transform(lambda s: s.sum() == 1); fs = fs[ok].copy()

    clean = fs.copy(); summ = []
    for f in FEATURES:
        lo, hi = iqr(fs[f]); no = int(((fs[f] < lo) | (fs[f] > hi)).sum())
        summ.append({"feature": f, "low_fence": round(lo, 3), "high_fence": round(hi, 3),
                     "n_outliers": no, "pct": round(100*no/len(fs), 2), "max_before": round(fs[f].max(), 2)})
        clean[f] = clean[f].clip(lo, hi)
    pd.DataFrame(summ).to_csv(f"{OUT}/outliers_summary.csv", index=False)

    X = clean[FEATURES].values; y = clean.chosen.values
    sc = StandardScaler().fit(X); Xs = sc.transform(X)
    lr = LogisticRegression(class_weight="balanced", max_iter=2000).fit(Xs, y)
    coef = lr.coef_[0]; lrs = np.abs(coef) / np.abs(coef).sum()
    pos = (y == 0).sum() / max((y == 1).sum(), 1)
    xgb = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.9,
                        colsample_bytree=0.9, scale_pos_weight=pos, eval_metric="logloss", verbosity=0).fit(X, y)
    xgs = xgb.feature_importances_ / xgb.feature_importances_.sum()
    W = pd.DataFrame({"coef": ["b1", "b2", "b3"], "feature": FEATURES, "LR_coef_std": np.round(coef, 4),
        "direction": ["+" if c >= 0 else "-" for c in coef], "LR_weight_share": np.round(lrs, 3),
        "XGB_weight_share": np.round(xgs, 3)})
    W.to_csv(f"{OUT}/learned_weights.csv", index=False)
    with open(f"{OUT}/model_params.json", "w") as fh:
        json.dump({"features": FEATURES, "note": "utilisation removed — 3-feature model",
                   "standardize_mean": sc.mean_.tolist(), "standardize_std": sc.scale_.tolist(),
                   "coef": coef.tolist(), "intercept": float(lr.intercept_[0]),
                   "formula": "score = 1/(1+exp(-(intercept + sum coef_j*((x_j-mean_j)/std_j))))"}, fh, indent=2)

    def top1(s):
        d = clean.assign(_s=s); return d.loc[d.groupby("choice_id")._s.idxmax()].chosen.mean()
    val = pd.DataFrame({"method": ["nearest_baseline", "logistic_regression", "xgboost"],
        "top1_accuracy": [round(top1(-clean.m_dist.values), 3), round(top1(lr.predict_proba(Xs)[:, 1]), 3),
                          round(top1(xgb.predict_proba(X)[:, 1]), 3)]})
    val.to_csv(f"{OUT}/model_validation.csv", index=False)

    # station scores top-10 (feeds the benefit + capacity-aware sims)
    mean, std, ic = sc.mean_, sc.scale_, float(lr.intercept_[0]); srows = []
    for _, r in df.iterrows():
        soc = float(r.soc_at_low_point); rng = C.MAX_RANGE(soc); safe = C.reachable_km(soc); iv = ideal_by.get(r.bms_id, "")
        pool = [c for c in enr_candidates(r) if c[1] <= rng]
        if not pool: continue
        feats = np.array([[d, s, w] for _, d, s, w in pool], dtype=float)
        z = ic + ((feats - mean) / std) @ coef; prob = 1 / (1 + np.exp(-z)); nrm = prob / prob.max()
        for rank, i in enumerate(np.argsort(-nrm)[:TOP_N], 1):
            n, d, s, w = pool[i]
            srows.append({"bms_id": r.bms_id, "soc_%": soc, "rank": rank, "station": n, "score": round(float(nrm[i]), 3),
                "m_dist_km": d, "swap_batt": s, "people_wait": w, "within_safe_radius": d <= safe,
                "model_prob": round(float(prob[i]), 4), "is_ideal": n.strip().lower() == iv})
    scores = pd.DataFrame(srows); scores.to_csv(C.SCORES_TOP10, index=False)

    # weights bar chart
    fig, ax = plt.subplots(figsize=(8, 5)); xp = np.arange(3); w = 0.38
    ax.bar(xp - w/2, lrs, w, label="Logistic Regression", color="#1F4E78")
    ax.bar(xp + w/2, xgs, w, label="XGBoost", color="#E1701A")
    for i, (a, bb) in enumerate(zip(lrs, xgs)):
        ax.text(i - w/2, a + .01, f"{a:.2f}", ha="center", fontsize=9); ax.text(i + w/2, bb + .01, f"{bb:.2f}", ha="center", fontsize=9)
    ax.set_xticks(xp); ax.set_xticklabels([f"{c}\n{f}" for c, f in zip(["b1", "b2", "b3"], FEATURES)])
    ax.set_ylabel("weight share"); ax.legend(); ax.grid(axis="y", alpha=.3)
    ax.set_title("3-feature weights: b1*m_dist + b2*swap_batt + b3*people_wait  (no utilisation)")
    fig.tight_layout(); fig.savefig(f"{OUT}/weights_bar.png", dpi=120); plt.close(fig)

    # presentation formula sheet (mirrors the 'Without util' layout, FRESH numbers)
    write_formula_xlsx(sc, coef, ic, lrs, val, W)
    print("=== FRESH 3-feature formula ==="); print(W.to_string(index=False))
    print("intercept b0 =", round(ic, 4))
    print("mean(mu):", np.round(sc.mean_, 4).tolist(), " std(sigma):", np.round(sc.scale_, 4).tolist())
    print("validation top-1:", val.set_index("method").top1_accuracy.to_dict())

def write_formula_xlsx(sc, coef, ic, lrs, val, W):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    wb = Workbook(); ws = wb.active; ws.title = "Formula_3feature"
    mu, sd = sc.mean_, sc.scale_
    rows = [["3-FEATURE MODEL  ·  distance · swappable batteries · people waiting  (NO utilisation)"],
            ["Model: standardized logistic regression (revealed-preference choice model)"], [],
            ["feature", "mean (mu)", "std (sigma)", "coef (beta)", "weight share"]]
    for i, f in enumerate(FEATURES):
        rows.append([f, round(float(mu[i]), 4), round(float(sd[i]), 4), round(float(coef[i]), 4), f"{lrs[i]:.1%}"])
    rows += [["intercept (b0)", "", "", round(ic, 4), ""], [],
             ["FORMULA"],
             ["1. Standardize", "z_j = (x_j - mu_j) / sigma_j"],
             ["2. Logit score", "s = b0 + sum_j beta_j * z_j"],
             ["3. Probability", "model_prob = 1 / (1 + e^(-s))"],
             ["4. Recommend", "pick the reachable candidate with the highest model_prob"], [],
             ["Expanded (x = raw feature value):"],
             [f"s = {ic:.4f} + ({coef[0]:.4f})*((d - {mu[0]:.4f})/{sd[0]:.4f}) + "
              f"({coef[1]:.4f})*((b - {mu[1]:.4f})/{sd[1]:.4f}) + "
              f"({coef[2]:.4f})*((w - {mu[2]:.4f})/{sd[2]:.4f})"],
             ["where d = distance km, b = swappable batteries, w = people waiting"], [],
             ["Validation (top-1 accuracy):",
              f"nearest {val.iloc[0].top1_accuracy:.0%} | logistic {val.iloc[1].top1_accuracy:.0%} | xgboost {val.iloc[2].top1_accuracy:.0%}"],
             ["Note:", "utilisation feature removed entirely. Last-battery (+5) penalty applies in the "
                       "ideal-label step only, not in this logit."]]
    for r in rows: ws.append(r)
    ws["A1"].font = Font(bold=True, size=13); ws["A2"].font = Font(italic=True, color="555555")
    for cell in ("A4", "B4", "C4", "D4", "E4"):
        ws[cell].font = Font(bold=True, color="FFFFFF"); ws[cell].fill = PatternFill("solid", fgColor="7030A0")
    ws.column_dimensions["A"].width = 22
    for col in "BCDE": ws.column_dimensions[col].width = 16
    ws["A16"].font = ws["A9"].font = Font(bold=True)
    wb.save(f"{OUT}/formula_3feature.xlsx")

if __name__ == "__main__":
    main()
