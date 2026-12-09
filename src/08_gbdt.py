# %% [markdown]
# # 08 - Gradient Boosting modelleri (LightGBM / XGBoost / CatBoost) + Optuna
# 1) Her model için Optuna ile hiperparametre arama; CV = TimeSeriesSplit (geçmişle eğit, gelecekte doğrula)
# 2) Ayarlı 3 model tam train ile eğitilir, test'te değerlendirilir; EN İYİ MODEL CV skoruna göre seçilir
# 3) En iyi modelle: MVI karşılaştırması (simple / knn / mice) ve dengesizlik deneyleri (ağırlık / SMOTENC / CTGAN)
# Not: ağaçlar ölçekten etkilenmez ve kategorikleri kendileri işler → one-hot / ölçekleme yok.

# %% ADIM 0 - Kütüphaneler ve ayarlar
import os
import time

import catboost as cb
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

PROC = "data/processed"
PRED_DIR = "reports/predictions"
os.makedirs(PRED_DIR, exist_ok=True)
RANDOM_STATE = 42
N_TRIALS = {"lightgbm": 40, "xgboost": 40, "catboost": 25}    # CatBoost ~7 kat yavaş → daha az deneme
optuna.logging.set_verbosity(optuna.logging.WARNING)

train = pd.read_parquet(f"{PROC}/train_mvi_mice_enc.parquet")
test = pd.read_parquet(f"{PROC}/test_mvi_mice_enc.parquet")
helper_cols = ["TransactionID", "TransactionDT", "isFraud"]
features = [c for c in train.columns if c not in helper_cols]
cat_cols = [c for c in features if train[c].dtype == "category"]
assert train.TransactionDT.is_monotonic_increasing, "TimeSeriesSplit için train zamana göre sıralı olmalı"


# %% ADIM 1 - Ortak yardımcı fonksiyonlar
def prepare(df, name):
    """Modelin beklediği girdi: CatBoost kategorikleri metin ister, diğerleri pandas 'category' türünü kullanır."""
    X = df[features].copy()
    if name == "catboost":
        X[cat_cols] = X[cat_cols].astype(str)
    return X


def make_model(name, params, weighted=False):
    """Sabit ayarlar + Optuna'nın bulduğu parametreler. weighted=True → fraud hatası daha pahalı (dengesizlik için)."""
    if name == "lightgbm":
        return lgb.LGBMClassifier(**params, subsample_freq=1, random_state=RANDOM_STATE, verbose=-1,
                                  importance_type="gain",          # önem = hatayı toplam ne kadar azalttı
                                  class_weight="balanced" if weighted else None)
    if name == "xgboost":
        spw = (train.isFraud == 0).sum() / train.isFraud.sum() if weighted else 1   # normal/fraud ≈ 12.4
        return xgb.XGBClassifier(**params, tree_method="hist", enable_categorical=True,
                                 random_state=RANDOM_STATE, scale_pos_weight=spw)
    if name == "catboost":
        return cb.CatBoostClassifier(**params, cat_features=cat_cols, random_seed=RANDOM_STATE, verbose=0,
                                     auto_class_weights="Balanced" if weighted else None)


def suggest_params(trial, name):
    """Optuna'nın arama uzayı. log=True: küçük değerler (0.01, 0.02...) daha sık denenir."""
    if name == "lightgbm":
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 1000),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),           # ağaç karmaşıklığı
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 200, log=True),  # yaprakta min örnek
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),                    # her ağaca satırların %'si
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),      # her ağaca sütunların %'si
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True)}        # L2 düzenlileştirme
    if name == "xgboost":
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 1000),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "min_child_weight": trial.suggest_float("min_child_weight", 1, 20, log=True),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True)}
    if name == "catboost":
        return {"iterations": trial.suggest_int("iterations", 200, 1000),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "depth": trial.suggest_int("depth", 4, 8),                                   # simetrik ağaç derinliği
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 10, log=True)}


def cv_score(name, params, df):
    """TimeSeriesSplit: kat 1 → ilk %20 ile eğit, sonraki %20'de doğrula; kat 4 → ilk %80 ile eğit, son %20'de doğrula."""
    X, y = prepare(df, name), df.isFraud
    scores = []
    for tr_idx, va_idx in TimeSeriesSplit(n_splits=4).split(X):
        model = make_model(name, params).fit(X.iloc[tr_idx], y.iloc[tr_idx])
        scores.append(average_precision_score(y.iloc[va_idx], model.predict_proba(X.iloc[va_idx])[:, 1]))
    return float(np.mean(scores))


def evaluate(model, name, train_df, label, save_as=None, test_df=test):
    """Tam train ile eğit, GERÇEK test setinde ölç; istenirse tahminleri ortak grafikler için kaydet."""
    model.fit(prepare(train_df, name), train_df.isFraud)
    proba = model.predict_proba(prepare(test_df, name))[:, 1]
    pred = (proba >= 0.5).astype(int)
    if save_as:
        pd.DataFrame({"TransactionID": test_df.TransactionID, "y_true": test_df.isFraud, "score": proba, "pred": pred}) \
          .to_parquet(f"{PRED_DIR}/{save_as}.parquet", index=False)
    y = test_df.isFraud
    return {"deney": label, "PR-AUC": average_precision_score(y, proba), "ROC-AUC": roc_auc_score(y, proba),
            "Macro-F1": f1_score(y, pred, average="macro"), "Weighted-F1": f1_score(y, pred, average="weighted"),
            "Fraud-F1": f1_score(y, pred)}


# %% ADIM 2 - Optuna ile hiperparametre arama (sadece GERÇEK train, zamana göre CV)
best_params, cv_best = {}, {}
for name in N_TRIALS:
    start = time.time()
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(lambda trial: cv_score(name, suggest_params(trial, name), train), n_trials=N_TRIALS[name])
    best_params[name], cv_best[name] = study.best_params, study.best_value
    study.trials_dataframe().to_csv(f"{PROC}/optuna_{name}.csv", index=False)
    print(f"{name:9s}: {N_TRIALS[name]} deneme, {(time.time() - start) / 60:.1f} dk | en iyi CV PR-AUC {study.best_value:.4f}"
          f" | ilk deneme {study.trials[0].value:.4f}")
    print(f"           parametreler: { {k: round(v, 4) if isinstance(v, float) else v for k, v in study.best_params.items()} }")

# %% ADIM 3 - Ayarlı 3 model: tam train ile eğit, test'te değerlendir
rows = []
for name in N_TRIALS:
    r = evaluate(make_model(name, best_params[name]), name, train, name, save_as=f"{name}_gercek")
    rows.append({"CV PR-AUC": cv_best[name], **r})
models_res = pd.DataFrame(rows)
best = max(cv_best, key=cv_best.get)                         # seçim CV'ye göre (test'e bakmadan)
print(f"\nModel karşılaştırması (test: 10000 gerçek satır, PR-AUC rastgele = {test.isFraud.mean():.3f}):")
print(models_res.round(4).to_string(index=False))
print(f"→ CV'ye göre en iyi model: {best}")

# Özellik önemleri (zorunlu grafik 4'te TabNet ile karşılaştırılacak)
final = make_model(best, best_params[best]).fit(prepare(train, best), train.isFraud)
imp = pd.Series(final.feature_importances_, index=features).sort_values(ascending=False)
imp.to_csv(f"{PROC}/feature_importance_{best}.csv", header=["onem"])
print("En önemli 10 özellik:", imp.head(10).round(1).to_dict())

# %% ADIM 4 - MVI karşılaştırması: aynı model ve parametreler, sadece doldurma yöntemi değişiyor
rows = []
for v in ["simple", "knn", "mice"]:
    tr_v = pd.read_parquet(f"{PROC}/train_mvi_{v}_enc.parquet")
    te_v = pd.read_parquet(f"{PROC}/test_mvi_{v}_enc.parquet")
    r = evaluate(make_model(best, best_params[best]), best, tr_v, f"MVI: {v}", test_df=te_v)  # test de aynı versiyondan
    rows.append({"CV PR-AUC": cv_score(best, best_params[best], tr_v), **r})
mvi_res = pd.DataFrame(rows)
print(f"\nMVI karşılaştırması ({best}):")
print(mvi_res.round(4).to_string(index=False))

# %% ADIM 5 - Dengesizlik deneyleri (en iyi model)
experiments = {"gercek": (train, False), "agirlikli": (train, True),
               "smotenc": (pd.read_parquet(f"{PROC}/train_aug_smotenc.parquet"), False),
               "ctgan": (pd.read_parquet(f"{PROC}/train_aug_ctgan.parquet"), False)}
rows = [evaluate(make_model(best, best_params[best], weighted=w), best, df, label, save_as=f"{best}_{label}")
        for label, (df, w) in experiments.items()]
imb_res = pd.DataFrame(rows)
print(f"\nDengesizlik deneyleri ({best}):")
print(imb_res.round(4).to_string(index=False))

pd.concat([models_res.assign(bolum="model"), mvi_res.assign(bolum="mvi"), imb_res.assign(bolum="dengesizlik")]) \
  .to_csv(f"{PROC}/results_gbdt.csv", index=False)
pd.Series(best_params).to_json(f"{PROC}/best_params_gbdt.json")
print("\nKaydedildi: results_gbdt.csv, best_params_gbdt.json, optuna_*.csv, feature_importance, tahminler")
