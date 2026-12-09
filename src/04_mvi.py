# %% [markdown]
# # 04 - Eksik değer doldurma (Missing Value Imputation, MVI)
# 1) EDA kararlarını uygula   2) Kategorik eksikler → "missing" kategorisi
# 3) Sayısal eksikler için 3 yöntemi MASKELEME DENEYİ ile karşılaştır: Simple (medyan) / KNN / MICE
# 4) Her yöntemi train'e fit edip train + test'e uygula, 3 versiyonu da kaydet (model aşamasında karşılaştırılacak)

# %% ADIM 0 - Kütüphaneler ve ayarlar
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (IterativeImputer'ı aktif eder)
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler

PROC = "data/processed"
FIG_DIR = "reports/figures"
MASK_RATIO = 0.10        # maskeleme deneyinde silinecek dolu değer oranı
RANDOM_STATE = 42

train = pd.read_parquet(f"{PROC}/train.parquet")
test = pd.read_parquet(f"{PROC}/test.parquet")
helper_cols = ["TransactionID", "TransactionDT", "isFraud"]

# %% ADIM 1 - EDA kararlarını uygula (sabit kurallar → train ve test'e aynen uygulanır, leakage yok)
train = train.drop(columns=["C5", "C9"])                        # tek değerli sütunlar
test = test.drop(columns=["C5", "C9"])
for df in (train, test):
    for c in ["D4", "D15"]:
        df.loc[df[c] < 0, c] = np.nan                           # negatif gün farkı geçersiz → NaN
    df["TransactionAmt"] = np.log(df["TransactionAmt"])          # çarpıklık 4.40 → -0.05

cat_cols = [c for c in train.columns if train[c].dtype == "category"]
num_cols = [c for c in train.columns if c not in helper_cols + cat_cols]
na_cols = [c for c in num_cols if train[c].isna().any()]        # doldurulacak sayısal sütunlar
print(f"{len(cat_cols)} kategorik, {len(num_cols)} sayısal sütun. Eksiği olan sayısal: {na_cols}")

# %% ADIM 2 - Kategorik eksikler → "missing" kategorisi
# Gerekçe (EDA): eksiklik fraud ile ilişkili; mod ile doldurmak bu bilgiyi siler.
for df in (train, test):
    for c in cat_cols:
        df[c] = df[c].cat.add_categories("missing").fillna("missing")
print("Kategorik sütunlarda kalan eksik değer:", int(train[cat_cols].isna().sum().sum()))

# %% ADIM 3 - Doldurma yöntemleri
# Her fonksiyon, doldurulacak veriyi (X) alıp bir doldurucu döndürür. Hepsi aynı şekilde kullanılır:
#   make(X).fit_transform(X)   veya   make(X_train).fit(X_train).transform(X_test)

def make_simple(X):
    return SimpleImputer(strategy="median")


def make_mice(X):
    # Her eksik sütunu diğer sütunlardan tahmin eden regresyon (varsayılan: BayesianRidge).
    # min_value / max_value: doğrusal regresyon imkânsız değerler üretebilir (ör. negatif gün farkı).
    #   Doldurulan değerleri her sütunun gözlenen [min, max] aralığına sınırlıyoruz.
    # max_iter=20: 10 turda yakınsamadığı (ConvergenceWarning) için tur sayısı artırıldı.
    return IterativeImputer(max_iter=20, random_state=RANDOM_STATE,
                            min_value=np.nanmin(X, axis=0), max_value=np.nanmax(X, axis=0))


def make_knn(X):
    return ScaledKNNImputer(k=5)


class ScaledKNNImputer:
    """KNN mesafe hesapladığı için önce ölçekler, doldurur, sonra ölçeği geri çevirir."""

    def __init__(self, k=5):
        self.scaler = StandardScaler()        # NaN'ları yok sayarak ortalama/std hesaplar
        self.knn = KNNImputer(n_neighbors=k)

    def fit(self, X):
        self.knn.fit(self.scaler.fit_transform(X))
        return self

    def transform(self, X):
        filled_scaled = self.knn.transform(self.scaler.transform(X))
        return self.scaler.inverse_transform(filled_scaled)     # orijinal birimlere dön

    def fit_transform(self, X):
        return self.fit(X).transform(X)


methods = {"simple": make_simple, "knn": make_knn, "mice": make_mice}

# %% ADIM 4 - Maskeleme deneyi: dolu değerlerin %10'unu sil, doldur, gerçeğiyle karşılaştır
X = train[num_cols].to_numpy(dtype=float)
rng = np.random.default_rng(RANDOM_STATE)

observed = ~np.isnan(X)                                # True = dolu hücre
na_idx = [num_cols.index(c) for c in na_cols]          # sadece eksiği olan sütunlarda maskele
mask = np.zeros_like(observed)
for j in na_idx:
    rows = np.flatnonzero(observed[:, j])              # bu sütunda dolu olan satırlar
    chosen = rng.choice(rows, size=int(len(rows) * MASK_RATIO), replace=False)
    mask[chosen, j] = True

X_masked = X.copy()
X_masked[mask] = np.nan                                # seçilen hücreleri yapay olarak sil
print(f"\nMaskelenen hücre sayısı: {mask.sum()} (gerçek değerleri biliniyor)")

results, filled_versions = [], {}
for name, make in methods.items():
    start = time.time()
    X_filled = make(X_masked).fit_transform(X_masked)
    seconds = time.time() - start
    filled_versions[name] = X_filled
    for j in na_idx:
        true = X[mask[:, j], j]                        # gerçek değerler
        pred = X_filled[mask[:, j], j]                 # yöntemin tahminleri
        rmse = np.sqrt(np.mean((true - pred) ** 2))
        results.append({"yontem": name, "sutun": num_cols[j], "NRMSE": rmse / true.std(), "sure_sn": seconds})
    print(f"  {name:6s} bitti: {seconds:.1f} sn")

res = pd.DataFrame(results)
table = res.pivot(index="sutun", columns="yontem", values="NRMSE")[list(methods)]
print("\nSütun bazında NRMSE (küçük = iyi, 1 ≈ ortalamayı yazmak kadar):")
print(table.round(3).to_string())
print("\nOrtalama NRMSE:", table.mean().round(3).to_dict())
print("Süre (sn):", res.groupby("yontem").sure_sn.first().round(1).to_dict())

# Grafik: sütun bazında NRMSE karşılaştırması
table.plot.bar(figsize=(13, 4), edgecolor="black", color=["gray", "steelblue", "seagreen"])
plt.axhline(1, color="black", linestyle="--", linewidth=1, label="NRMSE = 1")
plt.ylabel("NRMSE")
plt.title("MVI methods: masking experiment (train)")
plt.legend()
plt.savefig(f"{FIG_DIR}/08_mvi_nrmse.png", dpi=120, bbox_inches="tight")
plt.close()

# %% ADIM 5 - Dağılım korunuyor mu? (örnek sütun: D15)
# Gerçek (gözlenen) değerlerin dağılımı ile her yöntemin doldurduğu değerlerin dağılımı
j = num_cols.index("D15")
fig, axes = plt.subplots(1, 3, figsize=(15, 3.5), sharey=True)
bins = np.linspace(np.nanmin(X[:, j]), np.nanpercentile(X[:, j], 99), 40)
for ax, name in zip(axes, methods):
    ax.hist(X[mask[:, j], j], bins=bins, alpha=0.5, density=True, label="true value")
    ax.hist(filled_versions[name][mask[:, j], j], bins=bins, alpha=0.5, density=True, label="imputed")
    ax.set_title(f"D15 — {name}")
    ax.legend()
plt.savefig(f"{FIG_DIR}/09_mvi_distribution_D15.png", dpi=120, bbox_inches="tight")
plt.close()

print("\nStandart sapma (D15, maskelenen hücreler): gerçek "
      f"{X[mask[:, j], j].std():.1f} | " +
      " | ".join(f"{n} {filled_versions[n][mask[:, j], j].std():.1f}" for n in methods))

# %% ADIM 6 - Son doldurma: TRAIN'e fit, train + test'e uygula; missing indicator ekle
X_train = train[num_cols].to_numpy(dtype=float)
X_test = test[num_cols].to_numpy(dtype=float)

lo, hi = np.nanmin(X_train, axis=0), np.nanmax(X_train, axis=0)   # train'de gözlenen aralık
for name, make in methods.items():
    imputer = make(X_train).fit(X_train)               # sadece train'den öğren
    out = {}
    for split, df, Xs in (("train", train, X_train), ("test", test, X_test)):
        X_filled = imputer.transform(Xs)
        # Kontrol: SADECE doldurulan hücreler train aralığında mı? (1e-6 tolerans: kayan nokta hataları)
        was_na = np.isnan(Xs)
        outside = was_na & ((X_filled < lo - 1e-6) | (X_filled > hi + 1e-6))
        print(f"  {name}/{split}: doldurulan {was_na.sum()} hücreden aralık dışı kalan: {outside.sum()}")
        filled = pd.DataFrame(X_filled, columns=num_cols, index=df.index)
        indicators = df[na_cols].isna().astype("int8").add_suffix("_was_missing")
        out[split] = pd.concat([df[helper_cols + cat_cols], filled, indicators], axis=1)
        assert out[split][num_cols].isna().sum().sum() == 0, f"{name}/{split}: hâlâ NaN var!"
        out[split].to_parquet(f"{PROC}/{split}_mvi_{name}.parquet", index=False)
    print(f"Kaydedildi: train_mvi_{name}.parquet {out['train'].shape}, test_mvi_{name}.parquet {out['test'].shape}")
