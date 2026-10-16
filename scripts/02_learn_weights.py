# STAGE 02 — learn the weight of each feature (revealed-preference choice model).
# Ideal label per event = min hand-set 3-feature cost among reachable base stations with >=1 swappable pack
# (config.cost_3feature). Then: 1.5*IQR winsorise -> StandardScaler -> balanced Logistic Regression
# (+ XGBoost cross-check). Weight share = |coef| / sum|coef|.
import json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import config as C

FEATURES = ["m_dist", "swap_batt", "people_wait"]
ev = pd.read_csv(f"{C.INTER}/events.csv"); cd = pd.read_csv(f"{C.INTER}/candidates_long.csv")
cd = cd.merge(ev[["bms_id", "soc", "max_range_km"]], on="bms_id")
cd = cd[(cd.swap_batt >= C.MIN_SWAP_SHOW) & (cd.m_dist <= cd.max_range_km)].copy()
cd["cost"] = [C.cost_3feature(d, w, s) for d, w, s in zip(cd.m_dist, cd.people_wait, cd.swap_batt)]
idx = cd.groupby("bms_id").cost.idxmin()
cd["chosen"] = 0; cd.loc[idx.values, "chosen"] = 1
cd.to_csv(f"{C.INTER}/choice_set_labeled.csv", index=False)
print(f"choice sets {cd.bms_id.nunique():,} | candidate rows {len(cd):,}")
print("ideal-station concentration (top 5):", cd[cd.chosen == 1].station.value_counts().head(5).to_dict())

def iqr(s):
    q1, q3 = s.quantile(.25), s.quantile(.75); i = q3 - q1; return max(q1 - 1.5*i, 0.0), q3 + 1.5*i
clean = cd.copy(); fences = {}
for f in FEATURES:
    lo, hi = iqr(cd[f]); fences[f] = (lo, hi); clean[f] = clean[f].clip(lo, hi)
X, y = clean[FEATURES].values, clean.chosen.values
sc = StandardScaler().fit(X); Xs = sc.transform(X)
lr = LogisticRegression(class_weight="balanced", max_iter=3000).fit(Xs, y)
coef = lr.coef_[0]; share = np.abs(coef) / np.abs(coef).sum()
xgb = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
                    scale_pos_weight=(y == 0).sum()/max((y == 1).sum(), 1), eval_metric="logloss", verbosity=0).fit(X, y)
xs = xgb.feature_importances_ / xgb.feature_importances_.sum()
def top1(s): d = clean.assign(_s=s); return d.loc[d.groupby("bms_id")._s.idxmax()].chosen.mean()
acc = {"nearest": top1(-clean.m_dist.values), "logistic": top1(lr.predict_proba(Xs)[:, 1]), "xgboost": top1(xgb.predict_proba(X)[:, 1])}
W = pd.DataFrame({"feature": FEATURES, "mean": sc.mean_.round(4), "std": sc.scale_.round(4), "coef_std": coef.round(4),
                  "direction": ["+" if c >= 0 else "-" for c in coef], "LR_weight_share": share.round(3), "XGB_weight_share": xs.round(3)})
W.to_csv(f"{C.OUT}/learned_weights.csv", index=False)
json.dump({"features": FEATURES, "mean": sc.mean_.tolist(), "std": sc.scale_.tolist(), "coef": coef.tolist(),
           "intercept": float(lr.intercept_[0]), "fences": fences, "top1_accuracy": acc,
           "formula": "score = 1/(1+exp(-(intercept + sum coef_j*((clip(x_j)-mean_j)/std_j))))"},
          open(f"{C.OUT}/model_params.json", "w"), indent=2)
print("\n=== LEARNED WEIGHTS (peak 16-20 local, base stations, S3 wait) ===")
print(W.to_string(index=False)); print("intercept", round(float(lr.intercept_[0]), 4))
print("top-1 accuracy:", {k: round(v, 3) for k, v in acc.items()})

# ---- cross-check: weights from what riders ACTUALLY chose (no hand-set cost rule) ----
act = ev[ev.actual_code.notna()][["bms_id", "actual_code"]]
ac = cd.merge(act, on="bms_id")           # choice sets (swap>=1, in range) of riders with a known actual swap
sets = ac.groupby("bms_id").apply(lambda g: (g.station_code == g.actual_code).any(), include_groups=False)
ac = ac[ac.bms_id.isin(sets[sets].index)].copy(); ac["act"] = (ac.station_code == ac.actual_code).astype(int)
for f in FEATURES: ac[f] = ac[f].clip(*fences[f])
s2 = StandardScaler().fit(ac[FEATURES].values)
lr2 = LogisticRegression(class_weight="balanced", max_iter=3000).fit(s2.transform(ac[FEATURES].values), ac.act.values)
c2 = lr2.coef_[0]; sh2 = np.abs(c2) / np.abs(c2).sum()
A = pd.DataFrame({"feature": FEATURES, "coef_std": c2.round(4), "weight_share": sh2.round(3)})
A.to_csv(f"{C.OUT}/learned_weights_from_actual_choices.csv", index=False)
print(f"\n=== CROSS-CHECK: weights learned from riders' ACTUAL station choices ({ac.bms_id.nunique():,} riders) ===")
print(A.to_string(index=False))
