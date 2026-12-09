# %% [markdown]
# # 10 - Ortak değerlendirme ve zorunlu grafikler 4, 5, 6 + iş açısından eşik analizi
# Tüm sayılar reports/predictions/ altındaki test tahminlerinden hesaplanır (tek kaynak).
# Grafik 4: GBDT özellik önemi + TabNet özellik önemi + TabNet attention maskeleri
# Grafik 5: tüm modellerin ROC ve Precision-Recall eğrileri
# Grafik 6: 3 modelin normalize confusion matrix'leri (Perceptron / LightGBM / TabNet)

# %% ADIM 0 - Kütüphaneler ve ayarlar
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             roc_auc_score, roc_curve)

PROC = "data/processed"
PRED_DIR = "reports/predictions"
FIG_DIR = "reports/figures"

# Ana karşılaştırma: hepsi aynı GERÇEK train ile eğitildi, aynı test setinde ölçüldü
MODELS = {"Perceptron": "perceptron_gercek", "LightGBM": "lightgbm_gercek", "XGBoost": "xgboost_gercek",
          "CatBoost": "catboost_gercek", "TabNet": "tabnet_gercek"}
preds = {name: pd.read_parquet(f"{PRED_DIR}/{file}.parquet") for name, file in MODELS.items()}
y = preds["LightGBM"].y_true.to_numpy()
assert all((p.y_true.to_numpy() == y).all() for p in preds.values()), "tüm modeller aynı test satırlarında olmalı"

# %% ADIM 1 - Özet tablo (Accuracy de eklendi: neden yanıltıcı olduğunu göstermek için)
rows = []
for name, p in preds.items():
    rows.append({"model": name, "PR-AUC": average_precision_score(y, p.score), "ROC-AUC": roc_auc_score(y, p.score),
                 "Macro-F1": f1_score(y, p.pred, average="macro"), "Weighted-F1": f1_score(y, p.pred, average="weighted"),
                 "Fraud-F1": f1_score(y, p.pred), "Accuracy": (p.pred == y).mean()})
rows.append({"model": "Always predict normal", "PR-AUC": y.mean(), "ROC-AUC": 0.5, "Macro-F1":
             f1_score(y, np.zeros_like(y), average="macro"), "Weighted-F1": f1_score(y, np.zeros_like(y), average="weighted"),
             "Fraud-F1": 0.0, "Accuracy": 1 - y.mean()})
summary = pd.DataFrame(rows)
summary.to_csv(f"{PROC}/results_all_models.csv", index=False)
print("Ana karşılaştırma (gerçek train → gerçek test):")
print(summary.round(4).to_string(index=False))

# %% ADIM 2 - ZORUNLU GRAFİK 5: ROC ve PR eğrileri
colors = {"Perceptron": "gray", "LightGBM": "tab:green", "XGBoost": "tab:blue", "CatBoost": "tab:purple",
          "TabNet": "tab:orange"}
fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(14, 5.5))
for name, p in preds.items():
    fpr, tpr, _ = roc_curve(y, p.score)
    ax_roc.plot(fpr, tpr, color=colors[name], label=f"{name} (AUC={roc_auc_score(y, p.score):.3f})")
    prec, rec, _ = precision_recall_curve(y, p.score)
    ax_pr.plot(rec, prec, color=colors[name], label=f"{name} (AP={average_precision_score(y, p.score):.3f})")
ax_roc.plot([0, 1], [0, 1], "k--", linewidth=1, label="random (0.5)")
ax_roc.set(xlabel="False Positive Rate (false alarm rate)", ylabel="True Positive Rate (recall)", title="ROC curve")
ax_pr.axhline(y.mean(), color="black", linestyle="--", linewidth=1, label=f"random ({y.mean():.3f})")
ax_pr.set(xlabel="Recall (share of fraud caught)", ylabel="Precision (share of alerts that are fraud)",
          title="Precision-Recall curve")
for ax in (ax_roc, ax_pr):
    ax.legend(loc="lower right" if ax is ax_roc else "upper right", fontsize=9)
plt.savefig(f"{FIG_DIR}/15_roc_pr_curves.png", dpi=130, bbox_inches="tight")
plt.close()

# %% ADIM 3 - ZORUNLU GRAFİK 6: normalize confusion matrix grid (3 model türü)
# normalize="true": her satır gerçek sınıfa göre yüzde → alt sağ hücre = yakalanan fraud oranı (recall)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
for ax, name in zip(axes, ["Perceptron", "LightGBM", "TabNet"]):
    cm = confusion_matrix(y, preds[name].pred, normalize="true")
    sns.heatmap(cm, annot=True, fmt=".1%", cmap="Blues", vmin=0, vmax=1, cbar=False, ax=ax,
                xticklabels=["normal", "fraud"], yticklabels=["normal", "fraud"], annot_kws={"size": 13})
    ax.set(title=f"{name}  (Macro-F1 {f1_score(y, preds[name].pred, average='macro'):.3f})",
           xlabel="Predicted", ylabel="Actual")
plt.savefig(f"{FIG_DIR}/16_confusion_matrix_grid.png", dpi=130, bbox_inches="tight")
plt.close()

# %% ADIM 4 - ZORUNLU GRAFİK 4: özellik önemleri (LightGBM gain vs TabNet) + TabNet maskeleri
gbdt_imp = pd.read_csv(f"{PROC}/feature_importance_lightgbm.csv", index_col=0).onem
tab_imp = pd.read_csv(f"{PROC}/feature_importance_tabnet.csv", index_col=0).onem
gbdt_imp, tab_imp = gbdt_imp / gbdt_imp.sum(), tab_imp / tab_imp.sum()       # karşılaştırma için toplam = 1
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, imp, title, color in ((axes[0], gbdt_imp, "LightGBM (gain)", "tab:green"),
                              (axes[1], tab_imp, "TabNet (aggregated attention masks)", "tab:orange")):
    imp.nlargest(15).iloc[::-1].plot.barh(ax=ax, color=color, edgecolor="black")
    ax.set(title=f"{title}: top 15 features", xlabel="relative importance (sum = 1)")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/17_feature_importance_gbdt_vs_tabnet.png", dpi=130, bbox_inches="tight")
plt.close()
common = set(gbdt_imp.nlargest(15).index) & set(tab_imp.nlargest(15).index)
print(f"\nİki modelin ilk 15 özelliğinde ortak olanlar ({len(common)}):", sorted(common))

# TabNet maskeleri: her karar adımında, her test satırı için hangi özelliklere bakıldı?
m = np.load(f"{PROC}/tabnet_masks.npz")
steps = sorted(k for k in m.files if k.startswith("step"))
feat_order = pd.read_parquet(f"{PROC}/train_mvi_mice_enc.parquet").columns.drop(
    ["TransactionID", "TransactionDT", "isFraud"]).tolist()     # maskelerdeki sütun sırası = eğitimdeki sıra
rng = np.random.default_rng(42)
rows_idx = np.concatenate([rng.choice(np.flatnonzero(m["y"] == 1), 25, replace=False),
                           rng.choice(np.flatnonzero(m["y"] == 0), 25, replace=False)])   # 25 fraud + 25 normal
top = tab_imp.nlargest(25).index                                 # okunabilirlik: en önemli 25 özellik
cols = [feat_order.index(c) for c in top]
fig, axes = plt.subplots(1, len(steps), figsize=(5 * len(steps), 7), sharey=True)
for ax, s in zip(np.atleast_1d(axes), steps):
    sns.heatmap(m[s][rows_idx][:, cols], ax=ax, cmap="viridis", cbar=False, xticklabels=top,
                yticklabels=["fraud"] * 25 + ["normal"] * 25)
    ax.axhline(25, color="white", linewidth=2)
    ax.set_title(f"Decision step {int(s[4:]) + 1}: mask")
    ax.tick_params(axis="x", labelsize=7, rotation=90)
    ax.tick_params(axis="y", labelsize=5)
plt.suptitle("TabNet attention masks (row = test transaction, column = feature; bright = selected at this step)")
plt.savefig(f"{FIG_DIR}/18_tabnet_masks.png", dpi=130, bbox_inches="tight")
plt.close()
sparsity = np.mean([(m[s] == 0).mean() for s in steps])
print(f"TabNet maskelerinde sıfır olan ağırlık oranı (seyreklik): %{100 * sparsity:.1f}")

# %% ADIM 5 - İş açısından eşik analizi (en iyi model: LightGBM)
# Banka her işlemi inceleyemez: eşik seçimi "kaç alarm" ile "kaç fraud yakalanır" arasındaki dengedir.
score = preds["LightGBM"].score.to_numpy()
rows = []
for t in [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]:
    flag = score >= t
    tp = (flag & (y == 1)).sum()
    rows.append({"eşik": t, "alarm sayısı (10k işlemde)": int(flag.sum()),
                 "yakalanan fraud (recall)": tp / y.sum(), "alarmların doğru oranı (precision)": tp / max(flag.sum(), 1),
                 "yanlış alarm": int((flag & (y == 0)).sum())})
thr = pd.DataFrame(rows)
thr.to_csv(f"{PROC}/threshold_analysis_lightgbm.csv", index=False)
print(f"\nEşik analizi (LightGBM, test: {len(y)} işlem, {int(y.sum())} fraud):")
print(thr.round(3).to_string(index=False))

# En şüpheli %k işlemi incelersek fraud'ların ne kadarını yakalarız?
for k in [1, 5, 10]:
    top_k = np.argsort(-score)[: len(score) * k // 100]
    print(f"  En şüpheli %{k:2d} işlem incelenirse → fraud'ların %{100 * y[top_k].sum() / y.sum():.1f}'i yakalanır "
          f"(incelenenlerin %{100 * y[top_k].mean():.1f}'i gerçekten fraud)")
