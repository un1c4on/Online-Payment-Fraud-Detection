# %% [markdown]
# # 07 - Baseline model: Perceptron
# En basit doğrusal sınıflandırıcı: skor = w·x + b, skor > 0 ise fraud. Diğer modeller bununla kıyaslanacak.
# 1) Ön işleme: one-hot (kategorik) + log1p (çarpık sayısal) + StandardScaler → sadece TRAIN'e fit
# 2) GridSearchCV (penalty, alpha, eta0=öğrenme oranı) + zamana göre CV (TimeSeriesSplit), metrik PR-AUC
#    → sadece GERÇEK train'de (sentetik veri validasyona sızmasın)
# 3) Öğrenme eğrisi: epoch epoch train / validasyon PR-AUC (baseline performans takibi)
# 4) Dengesizlik için 4 deney: gerçek / class_weight="balanced" / +SMOTENC / +CTGAN → aynı gerçek test seti

# %% ADIM 0 - Kütüphaneler ve ayarlar
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Perceptron
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

PROC = "data/processed"
PRED_DIR = "reports/predictions"
FIG_DIR = "reports/figures"
os.makedirs(PRED_DIR, exist_ok=True)
RANDOM_STATE = 42

train = pd.read_parquet(f"{PROC}/train_mvi_mice_enc.parquet")
test = pd.read_parquet(f"{PROC}/test_mvi_mice_enc.parquet")
helper_cols = ["TransactionID", "TransactionDT", "isFraud"]
features = [c for c in train.columns if c not in helper_cols]
assert train.TransactionDT.is_monotonic_increasing, "TimeSeriesSplit için train zamana göre sıralı olmalı"

cat_cols = [c for c in features if train[c].dtype == "category"]
num_cols = [c for c in features if c not in cat_cols]                     # sayısal + frekans + 0/1 göstergeler
# Çarpık ve negatif değeri olmayan sütunlar → log1p (karar sadece train'e bakılarak verildi)
skewed = [c for c in num_cols if not c.endswith("_was_missing")
          and train[c].min() >= 0 and train[c].skew() > 2]
plain = [c for c in num_cols if c not in skewed]
print(f"{len(cat_cols)} kategorik (one-hot), {len(skewed)} çarpık (log1p + ölçek), {len(plain)} diğer sayısal (ölçek)")
print("log1p uygulananlar:", skewed)

# %% ADIM 1 - Ön işleme + model = tek Pipeline
# Pipeline sayesinde CV'nin her katında ölçekleyici/encoder SADECE o katın eğitim kısmına fit edilir (sızıntı yok).
preprocess = ColumnTransformer([
    ("kategorik", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ("carpik", Pipeline([("log", FunctionTransformer(np.log1p)), ("olcek", StandardScaler())]), skewed),
    ("sayisal", StandardScaler(), plain),
])


def make_model(**params):
    return Pipeline([("onisleme", preprocess),
                     ("model", Perceptron(random_state=RANDOM_STATE, max_iter=1000, **params))])


# %% ADIM 2 - Hiperparametre arama (GridSearchCV, sadece gerçek train)
# penalty: ağırlıkları küçük tutan düzenlileştirme (l2 = kare, l1 = mutlak değer → bazı ağırlıkları 0 yapar)
# alpha  : düzenlileştirmenin gücü
# eta0   : öğrenme oranı = her hatalı tahminde ağırlıkların ne kadar güncelleneceği (w ← w + eta0 · y · x)
param_grid = {"model__penalty": [None, "l2", "l1"], "model__alpha": [1e-5, 1e-4, 1e-3],
              "model__eta0": [0.01, 0.1, 1.0]}
cv = TimeSeriesSplit(n_splits=4)                     # geçmişle eğit, gelecekte doğrula (GBDT ile aynı)
search = GridSearchCV(make_model(), param_grid, cv=cv, scoring="average_precision", n_jobs=-1)
search.fit(train[features], train.isFraud)

cv_res = pd.DataFrame(search.cv_results_)[["param_model__penalty", "param_model__alpha", "param_model__eta0",
                                           "mean_test_score", "std_test_score"]]
print("\nGridSearchCV sonuçları (CV PR-AUC, ortalama ± std):")
print(cv_res.sort_values("mean_test_score", ascending=False).round(4).to_string(index=False))
best = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
print("En iyi parametreler:", best)
print("eta0'ya göre en iyi CV PR-AUC:", cv_res.groupby("param_model__eta0").mean_test_score.max().round(4).to_dict())

# %% ADIM 3 - Öğrenme eğrisi (en iyi parametrelerle, epoch epoch)
# Train'in ilk %80'i ile eğit, son %20'si (zamanca sonraki) ile doğrula. partial_fit = veriden 1 tur (epoch) geç.
cut = int(len(train) * 0.8)
tr_part, va_part = train.iloc[:cut], train.iloc[cut:]
prep = preprocess.fit(tr_part[features])                                # ön işleme sadece eğitim kısmına fit
X_tr, X_va = prep.transform(tr_part[features]), prep.transform(va_part[features])
curve_model = Perceptron(random_state=RANDOM_STATE, **best)
curve = []
for epoch in range(1, 51):
    curve_model.partial_fit(X_tr, tr_part.isFraud, classes=[0, 1])
    curve.append({"epoch": epoch,
                  "train": average_precision_score(tr_part.isFraud, curve_model.decision_function(X_tr)),
                  "validasyon": average_precision_score(va_part.isFraud, curve_model.decision_function(X_va))})
curve = pd.DataFrame(curve)
curve.rename(columns={"validasyon": "validation"}).plot(x="epoch", y=["train", "validation"], figsize=(8, 3.5), marker=".")
plt.ylabel("PR-AUC")
plt.title(f"Perceptron learning curve ({best})")
plt.savefig(f"{FIG_DIR}/13_perceptron_learning_curve.png", dpi=120, bbox_inches="tight")
plt.close()
print("Öğrenme eğrisi (validasyon PR-AUC): epoch 1 = %.3f, en iyi = %.3f (epoch %d), son = %.3f" % (
      curve.validasyon.iloc[0], curve.validasyon.max(), curve.validasyon.idxmax() + 1, curve.validasyon.iloc[-1]))

# %% ADIM 4 - Dengesizlik deneyleri (hepsi aynı en iyi parametrelerle, aynı gerçek test setinde)
experiments = {
    "gercek": (train, {}),
    "gercek_balanced": (train, {"class_weight": "balanced"}),          # fraud hatası ~12 kat daha pahalı
    "smotenc": (pd.read_parquet(f"{PROC}/train_aug_smotenc.parquet"), {}),
    "ctgan": (pd.read_parquet(f"{PROC}/train_aug_ctgan.parquet"), {}),
}
y_test = test.isFraud
results = []
for name, (df, extra) in experiments.items():
    model = make_model(**best, **extra).fit(df[features], df.isFraud)
    score = model.decision_function(test[features])                     # karar sınırına uzaklık (olasılık değil)
    pred = (score > 0).astype(int)                                      # Perceptron'un kendi kararı
    results.append({"egitim": name, "satir": len(df), "fraud_orani": round(df.isFraud.mean(), 3),
                    "PR-AUC": average_precision_score(y_test, score), "ROC-AUC": roc_auc_score(y_test, score),
                    "Macro-F1": f1_score(y_test, pred, average="macro"),
                    "Weighted-F1": f1_score(y_test, pred, average="weighted"),
                    "Fraud-F1": f1_score(y_test, pred)})
    # Ortak grafikler (ROC/PR, confusion matrix) için test skorlarını kaydet
    pd.DataFrame({"TransactionID": test.TransactionID, "y_true": y_test, "score": score, "pred": pred}) \
      .to_parquet(f"{PRED_DIR}/perceptron_{name}.parquet", index=False)

res = pd.DataFrame(results)
res.to_csv(f"{PROC}/results_perceptron.csv", index=False)
print(f"\nPerceptron test sonuçları (10000 gerçek satır, PR-AUC rastgele = {y_test.mean():.3f}):")
print(res.round(4).to_string(index=False))
