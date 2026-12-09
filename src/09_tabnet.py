# %% [markdown]
# # 09 - Derin tablo modeli: TabNet (pytorch-tabnet)
# TabNet, karar adımlarından (step) oluşan bir sinir ağıdır. Her adımda bir "attention mask" hangi
# özelliklere bakılacağını SEÇER (sparsemax → çoğu özelliğin ağırlığı tam 0). Bu yüzden yorumlanabilir.
# Ayarlanan parametreler:
#   n_d = n_a : karar ve attention katmanlarının genişliği (Nd, Na)
#   n_steps   : karar adımı sayısı (kaç kez özellik seçilip karar verilecek)
# 1) Ön işleme: kategorik → tam sayı kodu (embedding için), sayısal → log1p + StandardScaler (sadece train'e fit)
# 2) Train'in son %20'si (zamanca sonraki) validasyon: erken durdurma + parametre seçimi
# 3) En iyi model → gerçek test; eğitim eğrisi, maskeler ve özellik önemleri kaydedilir

# %% ADIM 0 - Kütüphaneler ve ayarlar
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from pytorch_tabnet.metrics import Metric
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

PROC = "data/processed"
PRED_DIR = "reports/predictions"
FIG_DIR = "reports/figures"
RANDOM_STATE = 42
GRID = [{"n_d": nd, "n_a": nd, "n_steps": steps} for nd in [8, 16, 32] for steps in [3, 5]]
torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

train = pd.read_parquet(f"{PROC}/train_mvi_mice_enc.parquet")
test = pd.read_parquet(f"{PROC}/test_mvi_mice_enc.parquet")
helper_cols = ["TransactionID", "TransactionDT", "isFraud"]
features = [c for c in train.columns if c not in helper_cols]
cat_cols = [c for c in features if train[c].dtype == "category"]
num_cols = [c for c in features if c not in cat_cols]
skewed = [c for c in num_cols if not c.endswith("_was_missing") and train[c].min() >= 0 and train[c].skew() > 2]

# Zamana göre: ilk %80 eğitim, son %20 validasyon
cut = int(len(train) * 0.8)
tr_part, va_part = train.iloc[:cut], train.iloc[cut:]
print(f"Eğitim {len(tr_part)} / validasyon {len(va_part)} / test {len(test)} satır, cihaz: "
      f"{'GPU' if torch.cuda.is_available() else 'CPU'}")


# %% ADIM 1 - Ön işleme (sinir ağı sayı ister; kategorikler embedding ile öğrenilecek)
def to_codes(df, c):
    """Kategoriyi tam sayıya çevir: train kategorileri 0..k-1, train'de görülmemiş → k ('bilinmeyen')."""
    codes = pd.Categorical(df[c], categories=train[c].cat.categories).codes   # görülmemiş → -1
    return np.where(codes == -1, len(train[c].cat.categories), codes)


scaler = StandardScaler().fit(np.log1p(tr_part[skewed]).join(tr_part[[c for c in num_cols if c not in skewed]]))


def to_matrix(df):
    num = np.log1p(df[skewed]).join(df[[c for c in num_cols if c not in skewed]])
    X = pd.DataFrame(scaler.transform(num), columns=num.columns, index=df.index)
    for c in cat_cols:
        X[c] = to_codes(df, c)
    return X[features].to_numpy(dtype=np.float32)          # sütun sırası = features


X_tr, X_va, X_te = to_matrix(tr_part), to_matrix(va_part), to_matrix(test)
y_tr, y_va, y_te = tr_part.isFraud.to_numpy(), va_part.isFraud.to_numpy(), test.isFraud.to_numpy()
cat_idxs = [features.index(c) for c in cat_cols]                       # kategorik sütunların konumu
cat_dims = [len(train[c].cat.categories) + 1 for c in cat_cols]        # +1: 'bilinmeyen' kodu


class PRAUC(Metric):
    """Erken durdurma için PR-AUC (diğer modellerle aynı ölçüt)."""
    def __init__(self):
        self._name, self._maximize = "pr_auc", True

    def __call__(self, y_true, y_score):
        return average_precision_score(y_true, y_score[:, 1])


def make_tabnet(params):
    return TabNetClassifier(**params, cat_idxs=cat_idxs, cat_dims=cat_dims, cat_emb_dim=4,
                            gamma=1.5,                     # aynı özelliği farklı adımlarda tekrar seçme cezası
                            mask_type="sparsemax",         # seyrek maske: çoğu özellik ağırlığı tam 0
                            optimizer_params={"lr": 2e-2}, seed=RANDOM_STATE, verbose=0)


def fit(model):
    # patience=15: validasyon PR-AUC 15 epoch iyileşmezse dur ve EN İYİ epoch'un ağırlıklarına dön
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_name=["val"], eval_metric=[PRAUC],
              max_epochs=100, patience=15, batch_size=1024, virtual_batch_size=128)
    return model


# %% ADIM 2 - Nd / Na / n_steps araması (validasyon PR-AUC'ye göre)
results, best_model, best_score = [], None, -1
for params in GRID:
    start = time.time()
    model = fit(make_tabnet(params))
    score = model.best_cost                                    # en iyi epoch'taki validasyon PR-AUC
    results.append({**params, "val PR-AUC": score, "en iyi epoch": model.best_epoch,
                    "sure_sn": time.time() - start})
    print(f"  {params} → val PR-AUC {score:.4f} ({time.time() - start:.0f} sn)")
    if score > best_score:
        best_model, best_score, best_params = model, score, params
grid_res = pd.DataFrame(results)
grid_res.to_csv(f"{PROC}/tabnet_grid.csv", index=False)
print("\nEn iyi TabNet:", best_params, f"val PR-AUC {best_score:.4f}")

# %% ADIM 3 - Test değerlendirmesi
proba = best_model.predict_proba(X_te)[:, 1]
pred = (proba >= 0.5).astype(int)
res = {"model": "tabnet", "PR-AUC": average_precision_score(y_te, proba), "ROC-AUC": roc_auc_score(y_te, proba),
       "Macro-F1": f1_score(y_te, pred, average="macro"), "Weighted-F1": f1_score(y_te, pred, average="weighted"),
       "Fraud-F1": f1_score(y_te, pred)}
pd.DataFrame([res]).to_csv(f"{PROC}/results_tabnet.csv", index=False)
pd.DataFrame({"TransactionID": test.TransactionID, "y_true": y_te, "score": proba, "pred": pred}) \
  .to_parquet(f"{PRED_DIR}/tabnet_gercek.parquet", index=False)
print(f"\nTabNet test sonucu (PR-AUC rastgele = {y_te.mean():.3f}):", {k: round(v, 4) if isinstance(v, float) else v
                                                                    for k, v in res.items()})

# %% ADIM 4 - Eğitim eğrisi (kayıp + validasyon PR-AUC)
hist = best_model.history
fig, ax1 = plt.subplots(figsize=(9, 3.5))
ax1.plot(hist["loss"], color="tab:blue", label="training loss")
ax1.set_xlabel("epoch")
ax1.set_ylabel("loss", color="tab:blue")
ax2 = ax1.twinx()
ax2.plot(hist["val_pr_auc"], color="tab:orange", label="validation PR-AUC")
ax2.set_ylabel("validation PR-AUC", color="tab:orange")
ax2.axvline(int(np.argmax(hist["val_pr_auc"])), color="gray", linestyle="--", linewidth=1)
plt.title(f"TabNet training {best_params}, dashed line: selected epoch")
plt.savefig(f"{FIG_DIR}/14_tabnet_training.png", dpi=120, bbox_inches="tight")
plt.close()

# %% ADIM 5 - Maskeler ve özellik önemleri (zorunlu grafik 4 için kaydedilir)
# explain(): her test satırı için her adımda hangi özelliğe ne kadar bakıldığını verir
explain, masks = best_model.explain(X_te)
pd.Series(best_model.feature_importances_, index=features).sort_values(ascending=False) \
  .to_csv(f"{PROC}/feature_importance_tabnet.csv", header=["onem"])
np.savez(f"{PROC}/tabnet_masks.npz", **{f"step{k}": v for k, v in masks.items()}, y=y_te, proba=proba)
print("TabNet en önemli 10 özellik:",
      pd.Series(best_model.feature_importances_, index=features).nlargest(10).round(3).to_dict())
best_model.save_model(f"{PROC}/tabnet_model")
