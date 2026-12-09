# %% [markdown]
# # 06 - Sentetik veri üretimi ve kalite ölçümü (Colab A100 üzerinde çalıştırıldı)
# Girdi: MICE ile doldurulmuş + frekans kodlanmış veri (train_mvi_mice_enc / test_mvi_mice_enc)
# 1) SMOTENC : fraud örnekleri arasında interpolasyonla yeni fraud üretir
# 2) CTGAN   : bütün tabloyu öğrenen GAN; hem tam sentetik veri hem de koşullu (isFraud=1) üretim
# 3) Benzerlik (fidelity): KS, Wasserstein, kategorik TVD, korelasyon farkı + dağılım grafikleri
# 4) Fayda (utility): TRTR / TSTR / Real+SMOTE / Real+CTGAN → hepsi AYNI GERÇEK test setinde
# KURAL: sentetik veri sadece TRAIN'den üretilir ve sadece train'e eklenir. Test %100 gerçek kalır.

# %% ADIM 0 - Kütüphaneler ve ayarlar
import os
import pickle
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTENC
from scipy.stats import ks_2samp, wasserstein_distance
from sdv.metadata import Metadata
from sdv.sampling import Condition
from sdv.single_table import CTGANSynthesizer
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

PROC = "data/processed"
FIG_DIR = "reports/figures"
os.makedirs(FIG_DIR, exist_ok=True)
RANDOM_STATE = 42
TARGET_RATIO = 0.5          # artırma sonrası fraud / normal oranı (1:2). 1:1 yapmıyoruz: verinin yarısı sentetik olurdu
CTGAN_EPOCHS = 300

train = pd.read_parquet(f"{PROC}/train_mvi_mice_enc.parquet")
test = pd.read_parquet(f"{PROC}/test_mvi_mice_enc.parquet")
helper_cols = ["TransactionID", "TransactionDT", "isFraud"]
features = [c for c in train.columns if c not in helper_cols]

# Sütun grupları
cat_cols = [c for c in features if train[c].dtype == "category"]          # 20 düşük kardinaliteli kategorik
ind_cols = [c for c in features if c.endswith("_was_missing")]            # 0/1 göstergeler → kategorik gibi davranılır
num_cols = [c for c in features if c not in cat_cols + ind_cols]          # sürekli sayısal (frekanslar dahil)
disc_cols = cat_cols + ind_cols                                           # sentetik üretimde "kesikli" sayılanlar

n_fraud = int(train.isFraud.sum())
n_normal = int((train.isFraud == 0).sum())
n_new = int(n_normal * TARGET_RATIO) - n_fraud                            # üretilecek sentetik fraud sayısı
print(f"Train: {n_fraud} fraud / {n_normal} normal → {n_new} sentetik fraud üretilecek (hedef 1:{1/TARGET_RATIO:.0f})")
print(f"{len(num_cols)} sayısal, {len(cat_cols)} kategorik, {len(ind_cols)} gösterge sütunu")


def fix_types(df):
    """Sentetik çıktıyı gerçek train ile AYNI türlere getirir (kategoriler, int8 göstergeler)."""
    df = df.copy()
    for c in cat_cols:
        df[c] = pd.Categorical(df[c].astype(str), categories=train[c].cat.categories)
    for c in ind_cols:
        df[c] = df[c].astype(int).astype("int8")
    return df


# %% ADIM 1 - SMOTENC
# SMOTE mesafeyle komşu bulur → sayısal sütunlar önce ölçeklenir, sonra ölçek geri çevrilir (KNN-MVI ile aynı mantık).
# Kategorik ve gösterge sütunları "categorical_features" olarak verilir: bunlarda interpolasyon yapılmaz,
# komşuların en sık değeri alınır (0.37 gibi anlamsız bir gösterge değeri oluşmasın diye).
start = time.time()
scaler = StandardScaler().fit(train[num_cols])
X = train[features].copy()
X[num_cols] = scaler.transform(X[num_cols])
for c in disc_cols:
    X[c] = X[c].astype(str)                                     # SMOTENC kategorikleri metin olarak bekler

smote = SMOTENC(categorical_features=disc_cols, sampling_strategy=TARGET_RATIO,
                k_neighbors=5, random_state=RANDOM_STATE)
X_res, y_res = smote.fit_resample(X, train.isFraud)

# fit_resample önce orijinal satırları, sonra yenileri ekler → sondaki satırlar sentetik
smote_fraud = X_res.iloc[len(X):].copy()
smote_fraud[num_cols] = scaler.inverse_transform(smote_fraud[num_cols])
# Ölçekle → geri çevir zinciri kayan nokta gürültüsü bırakır (0 → 3.5e-18); KS testi bunu "farklı değer" sayar.
# Train'de tam sayı olan sütunlar (C1-C14 sayaçları, frekanslar) yuvarlanır: "2.37 işlem" gerçekte olamaz.
# (CTGAN bunu enforce_rounding=True ile zaten yapıyor.)
int_cols = [c for c in num_cols if (train[c] == train[c].round()).all()]
smote_fraud[num_cols] = smote_fraud[num_cols].round(6)
smote_fraud[int_cols] = smote_fraud[int_cols].round()
smote_fraud = fix_types(smote_fraud)
smote_fraud["isFraud"] = 1
print(f"\nSMOTENC: {len(smote_fraud)} sentetik fraud, {time.time() - start:.1f} sn")

# %% ADIM 2 - CTGAN (GPU)
# Metadata: CTGAN'a her sütunun türünü söyler. "categorical" → one-hot + koşullu vektör, "numerical" → mod-özel normalizasyon
columns = {c: {"sdtype": "numerical"} for c in num_cols}
columns.update({c: {"sdtype": "categorical"} for c in disc_cols + ["isFraud"]})
metadata = Metadata.load_from_dict({"tables": {"train": {"columns": columns}}})

ctgan_input = train[features + ["isFraud"]].copy()
for c in disc_cols + ["isFraud"]:
    ctgan_input[c] = ctgan_input[c].astype(str)                 # kategorik sütunlar metin: "0"/"1" dahil

MODEL_PATH = f"{PROC}/ctgan_model.pkl"
if os.path.exists(MODEL_PATH):                                  # eğitim ~13 dk sürüyor: kayıtlı model varsa onu kullan
    with open(MODEL_PATH, "rb") as f:                           # (sıfırdan eğitmek için bu dosyayı silmek yeterli)
        synth = pickle.load(f)
    print(f"\nCTGAN: kayıtlı model yüklendi ({MODEL_PATH})")
else:
    start = time.time()
    synth = CTGANSynthesizer(metadata, epochs=CTGAN_EPOCHS, batch_size=500,
                             enforce_min_max_values=True, enable_gpu=True, verbose=False)
    synth.fit({"train": ctgan_input})                           # SDV 2.x: {tablo adı: veri}
    print(f"\nCTGAN eğitimi: {CTGAN_EPOCHS} epoch, {(time.time() - start) / 60:.1f} dk")
    synth.save(MODEL_PATH)

# Eğitim kayıpları: üretici (G) ve ayırt edici (D) yarışı
loss = synth.get_loss_values()
loss.plot(x="Epoch", y=["Generator Loss", "Discriminator Loss"], figsize=(9, 3.5))
plt.title("CTGAN training losses")
plt.savefig(f"{FIG_DIR}/10_ctgan_loss.png", dpi=120, bbox_inches="tight")
plt.close()

# Tekrarlanabilirlik: CTGAN örneklerken numpy + torch rastgeleliğini kullanır → tohumlar sabitlenir
# (aksi halde her çalıştırmada farklı sentetik veri ve farklı TSTR sonucu çıkar)
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

# (a) Tam sentetik veri seti (TSTR için): train ile aynı boyutta, koşulsuz → sınıf oranını da modelin öğrendiği gibi üretir
ctgan_full = fix_types(synth.sample(num_rows=len(train))["train"])         # SDV 2.x çıktısı da {tablo adı: veri}
ctgan_full["isFraud"] = ctgan_full["isFraud"].astype(int)
# (b) Sadece fraud (veri artırma için): koşullu üretim, isFraud = 1
ctgan_fraud = synth.sample_from_conditions([Condition({"isFraud": "1"}, num_rows=n_new)])["train"]
ctgan_fraud = fix_types(ctgan_fraud)
ctgan_fraud["isFraud"] = 1
print(f"CTGAN: tam veri {len(ctgan_full)} satır (fraud oranı %{100 * ctgan_full.isFraud.mean():.2f}, "
      f"gerçek %{100 * train.isFraud.mean():.2f}), koşullu {len(ctgan_fraud)} fraud")

# %% ADIM 3 - Benzerlik (fidelity): gerçek fraud ↔ sentetik fraud
real_fraud = train[train.isFraud == 1]
synthetic = {"SMOTENC": smote_fraud, "CTGAN": ctgan_fraud}
mu, sd = real_fraud[num_cols].mean(), real_fraud[num_cols].std().replace(0, 1)

rows = []
for name, syn in synthetic.items():
    for c in num_cols:
        ks = ks_2samp(real_fraud[c], syn[c]).statistic                     # ECDF'ler arası en büyük dikey fark
        # Wasserstein ölçeklenmiş veride → sütunlar arasında karşılaştırılabilir
        wd = wasserstein_distance((real_fraud[c] - mu[c]) / sd[c], (syn[c] - mu[c]) / sd[c])
        rows.append({"yontem": name, "sutun": c, "tur": "sayısal", "KS": ks, "Wasserstein": wd})
    for c in disc_cols:
        p = real_fraud[c].astype(str).value_counts(normalize=True)
        q = syn[c].astype(str).value_counts(normalize=True)
        tvd = 0.5 * p.sub(q, fill_value=0).abs().sum()                     # kategori oranları farkının yarısı (0-1)
        rows.append({"yontem": name, "sutun": c, "tur": "kategorik", "TVD": tvd})
fid = pd.DataFrame(rows)
fid.to_csv(f"{PROC}/synthetic_fidelity.csv", index=False)
print("\nBenzerlik özeti (küçük = gerçeğe daha yakın):")
print(fid.groupby("yontem")[["KS", "Wasserstein", "TVD"]].mean().round(3).to_string())
print("\nKS'si en kötü 5 sütun:")
for name in synthetic:
    worst = fid[(fid.yontem == name) & (fid.tur == "sayısal")].nlargest(5, "KS")
    print(f"  {name}: " + ", ".join(f"{r.sutun} {r.KS:.2f}" for r in worst.itertuples()))

# ZORUNLU GRAFİK 3 - Korelasyon farkı matrisi |corr(gerçek) - corr(sentetik)|
corr_cols = [c for c in num_cols if real_fraud[c].std() > 0]               # sabit sütunun korelasyonu tanımsız
corr_real = real_fraud[corr_cols].corr()
fig, axes = plt.subplots(1, 2, figsize=(20, 8.5))
corr_diff_mean = {}
for ax, (name, syn) in zip(axes, synthetic.items()):
    diff = (corr_real - syn[corr_cols].corr()).abs()
    corr_diff_mean[name] = diff.values[np.triu_indices(len(corr_cols), 1)].mean()
    sns.heatmap(diff, ax=ax, cmap="Reds", vmin=0, vmax=1, square=True, cbar_kws={"shrink": 0.6},
                xticklabels=True, yticklabels=True)
    ax.set_title(f"{name}: |Corr real − Corr synthetic|  (mean {corr_diff_mean[name]:.3f})")
    ax.tick_params(labelsize=6)
plt.savefig(f"{FIG_DIR}/11_correlation_difference.png", dpi=120, bbox_inches="tight")
plt.close()
print("\nOrtalama korelasyon farkı:", {k: round(v, 3) for k, v in corr_diff_mean.items()})

# ZORUNLU GRAFİK 2 - Gerçek ve sentetik dağılımlar (KDE), önemli sayısal sütunlar
kde_cols = ["TransactionAmt", "C1", "C13", "D1", "D15", "card1_freq"]
fig, axes = plt.subplots(2, 3, figsize=(16, 8))
for ax, c in zip(axes.ravel(), kde_cols):
    hi = real_fraud[c].quantile(0.99)                                      # uç değerler grafiği ezmesin
    for label, df, color in (("Real fraud", real_fraud, "black"), ("SMOTENC", smote_fraud, "tab:blue"),
                             ("CTGAN", ctgan_fraud, "tab:orange")):
        sns.kdeplot(df.loc[df[c] <= hi, c], ax=ax, label=label, color=color, linewidth=2 if label.startswith("R") else 1.3)
    ks_text = " | ".join(f"{n} KS={fid.query('yontem == @n and sutun == @c').KS.iloc[0]:.2f}" for n in synthetic)
    ax.set_title(f"{c}\n{ks_text}", fontsize=9)
axes[0, 0].legend()
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/12_real_vs_synthetic_kde.png", dpi=120, bbox_inches="tight")
plt.close()

# %% ADIM 4 - Fayda (utility): aynı model, aynı GERÇEK test seti
real_train = train[features + ["isFraud"]]
experiments = {
    "TRTR (gerçek)": real_train,
    "TSTR (sadece CTGAN)": ctgan_full[features + ["isFraud"]],
    "Gerçek + SMOTENC": pd.concat([real_train, smote_fraud[features + ["isFraud"]]], ignore_index=True),
    "Gerçek + CTGAN": pd.concat([real_train, ctgan_fraud[features + ["isFraud"]]], ignore_index=True),
}
X_test, y_test = test[features].copy(), test.isFraud
for c in cat_cols:                                                          # test'te train'de olmayan kategori → NaN
    X_test[c] = pd.Categorical(X_test[c].astype(str), categories=train[c].cat.categories)

util = []
for name, df in experiments.items():
    model = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=RANDOM_STATE)
    model.fit(df[features], df.isFraud)
    proba = model.predict_proba(X_test)[:, 1]
    util.append({"deney": name, "egitim_satir": len(df), "fraud_orani": round(df.isFraud.mean(), 3),
                 "PR-AUC": average_precision_score(y_test, proba), "ROC-AUC": roc_auc_score(y_test, proba),
                 "Macro-F1 (0.5)": f1_score(y_test, proba >= 0.5, average="macro")})
util = pd.DataFrame(util)
util.to_csv(f"{PROC}/synthetic_utility.csv", index=False)
print(f"\nFayda deneyleri (test: {len(test)} gerçek satır, fraud %{100 * y_test.mean():.2f}; PR-AUC rastgele = {y_test.mean():.3f}):")
print(util.round(4).to_string(index=False))

# %% ADIM 5 - Kaydet (model aşamasında kullanılacak artırılmış train setleri)
cols = helper_cols + features
smote_fraud[["TransactionID", "TransactionDT"]] = -1                        # sentetik satırların gerçek ID'si yok
ctgan_fraud[["TransactionID", "TransactionDT"]] = -1
pd.concat([train[cols], smote_fraud[cols]], ignore_index=True).to_parquet(f"{PROC}/train_aug_smotenc.parquet", index=False)
pd.concat([train[cols], ctgan_fraud[cols]], ignore_index=True).to_parquet(f"{PROC}/train_aug_ctgan.parquet", index=False)
ctgan_full.to_parquet(f"{PROC}/train_ctgan_full.parquet", index=False)
print("\nKaydedildi: train_aug_smotenc, train_aug_ctgan, train_ctgan_full (.parquet), ctgan_model.pkl")
