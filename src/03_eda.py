# %% [markdown]
# # 03 - Keşifsel veri analizi (EDA) ve veri kalitesi
# SADECE train verisi kullanılır (test verisi proje sonuna kadar kapalı kalır).
# Grafikler reports/figures/ klasörüne kaydedilir.

# %% ADIM 0 - Kütüphaneler ve ayarlar
import matplotlib
matplotlib.use("Agg")                 # grafikleri ekrana değil dosyaya çiz
import matplotlib.pyplot as plt
import missingno as msno
import numpy as np
import pandas as pd
import seaborn as sns

TRAIN_FILE = "data/processed/train.parquet"
FIG_DIR = "reports/figures"

train = pd.read_parquet(TRAIN_FILE)

helper_cols = ["TransactionID", "TransactionDT", "isFraud"]
cat_cols = [c for c in train.columns if train[c].dtype == "category"]
num_cols = [c for c in train.columns if c not in helper_cols + cat_cols]
features = cat_cols + num_cols
print(f"Train: {train.shape[0]} satır | {len(cat_cols)} kategorik + {len(num_cols)} sayısal özellik")

# %% ADIM 1 - Hedef değişkenin dağılımı (Week 2: value_counts + barplot)
counts = train.isFraud.value_counts()
print(f"\nNormal: {counts[0]}  Fraud: {counts[1]}  →  oran 1:{counts[0] / counts[1]:.1f}")

plt.figure(figsize=(5, 4))
plt.bar(["Normal (0)", "Fraud (1)"], counts.values, color=["steelblue", "firebrick"], edgecolor="black")
plt.ylabel("Number of transactions")
plt.title("Target distribution (train)")
plt.savefig(f"{FIG_DIR}/01_target_distribution.png", dpi=120, bbox_inches="tight")
plt.close()

# %% ADIM 2 - Sayısal sütunların özeti (Week 2: describe)
# describe(): count, mean, std, min, Q1, medyan, Q3, max
print("\nSeçili sayısal sütunların özeti:")
print(train[["TransactionAmt", "C1", "C13", "D1", "D15", "id_01", "id_02"]].describe().round(1).to_string())

# %% ADIM 3 - Sütun bazında eksik oranı
missing = (100 * train[features].isna().mean()).sort_values(ascending=False)
print(f"\nToplam eksik oranı: %{train[features].isna().mean().mean() * 100:.1f}")
print(f"Hiç eksiği olmayan sütun: {(missing == 0).sum()} | %50'den fazla eksik: {(missing > 50).sum()}")
print("\nEn çok eksik olan 12 sütun (%):")
print(missing.head(12).round(1).to_string())

plt.figure(figsize=(14, 4))
missing[missing > 0].plot.bar(color="gray", edgecolor="black")
plt.ylabel("Missing ratio (%)")
plt.title("Missing ratio per column (train)")
plt.savefig(f"{FIG_DIR}/02_missing_ratio_per_column.png", dpi=120, bbox_inches="tight")
plt.close()

# %% ADIM 4 - missingno grafikleri (ZORUNLU GRAFİK 1)
# Sadece eksiği olan sütunlar çizilir (eksiksiz sütunlar grafikte bilgi taşımaz)
cols_with_na = missing[missing > 0].index.tolist()

# matrix: her satır bir işlem, beyaz çizgiler = eksik değer. 5000 satırlık örnek yeterli.
msno.matrix(train[cols_with_na].sample(5000, random_state=42), figsize=(14, 6), fontsize=8, sparkline=False)
plt.savefig(f"{FIG_DIR}/03_missing_matrix.png", dpi=120, bbox_inches="tight")
plt.close()

# heatmap: iki sütunun eksikliği arasındaki korelasyon (1 = her zaman birlikte eksik)
msno.heatmap(train[cols_with_na], figsize=(14, 11), fontsize=8)
plt.savefig(f"{FIG_DIR}/04_missing_heatmap.png", dpi=120, bbox_inches="tight")
plt.close()

# dendrogram: eksiklik desenleri benzer olan sütunları ağaç şeklinde kümeler
msno.dendrogram(train[cols_with_na], figsize=(14, 6), fontsize=8)
plt.savefig(f"{FIG_DIR}/05_missing_dendrogram.png", dpi=120, bbox_inches="tight")
plt.close()

# Birlikte eksik olan sütun grupları: eksik oranları birebir aynı olan sütunlar
same_missing = missing[missing > 0].round(2).reset_index()
same_missing.columns = ["sutun", "eksik"]
groups = same_missing.groupby("eksik")["sutun"].apply(list)
print("\nEksik oranı birebir aynı olan sütun grupları (birlikte eksik olma ihtimali yüksek):")
for ratio, cols in groups.items():
    if len(cols) > 1:
        print(f"  %{ratio}: {cols}")

# %% ADIM 5 - Eksiklik fraud ile ilişkili mi?
# Her sütun için: değer EKSİKKEN fraud oranı vs. değer VARKEN fraud oranı
rows = []
for c in cols_with_na:
    is_na = train[c].isna()
    if is_na.sum() >= 200:                       # çok az eksik varsa oran güvenilmez, atla
        rows.append({
            "sutun": c,
            "eksik_%": 100 * is_na.mean(),
            "fraud_%_eksikken": 100 * train.loc[is_na, "isFraud"].mean(),
            "fraud_%_doluyken": 100 * train.loc[~is_na, "isFraud"].mean(),
        })
na_vs_fraud = pd.DataFrame(rows)
na_vs_fraud["fark"] = na_vs_fraud["fraud_%_eksikken"] - na_vs_fraud["fraud_%_doluyken"]
na_vs_fraud = na_vs_fraud.sort_values("fark", key=abs, ascending=False)
print(f"\nGenel fraud oranı: %{100 * train.isFraud.mean():.2f}")
print("Eksikliğin fraud oranını en çok değiştirdiği 10 sütun:")
print(na_vs_fraud.head(10).round(2).to_string(index=False))

# %% ADIM 6 - IQR yöntemiyle aykırı değer analizi (Week 5)
# Her sayısal sütun için: Q1, Q3, IQR, sınırlar ve sınır dışında kalanların fraud oranı
# NOT: Bu sınırlar sadece TRAIN'den hesaplanıyor (leakage yok).
rows = []
for c in num_cols:
    x = train[c].dropna()                                  # eksik değerler hesaplamaya katılmaz
    q1, q3 = np.percentile(x, 25), np.percentile(x, 75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    is_out = (train[c] < lower) | (train[c] > upper)       # NaN karşılaştırması False verir
    is_extreme = (train[c] < q1 - 3 * iqr) | (train[c] > q3 + 3 * iqr)
    rows.append({
        "sutun": c, "Q1": q1, "Q3": q3, "IQR": iqr,
        "aykiri_%": 100 * is_out.sum() / len(x),
        "uc_aykiri_%(k=3)": 100 * is_extreme.sum() / len(x),
        "fraud_%_aykiri": 100 * train.loc[is_out, "isFraud"].mean() if is_out.any() else np.nan,
    })
outliers = pd.DataFrame(rows)

zero_iqr = outliers[outliers.IQR == 0].sutun.tolist()
print(f"\nIQR = 0 olan {len(zero_iqr)} sütun (Q1 = Q3 → IQR yöntemi burada anlamsız):", zero_iqr)
print("\nIQR > 0 olan sütunlarda aykırı değer oranı (genel fraud oranı %{:.2f}):".format(100 * train.isFraud.mean()))
print(outliers[outliers.IQR > 0].sort_values("aykiri_%", ascending=False).round(2).to_string(index=False))

# %% ADIM 7 - TransactionAmt: standart sapma yöntemi vs IQR (Week 5)
amt = train["TransactionAmt"]
mu, sigma = amt.mean(), amt.std()
q1, q3 = np.percentile(amt, 25), np.percentile(amt, 75)
iqr = q3 - q1
print(f"\nTransactionAmt  ortalama={mu:.1f}  medyan={amt.median():.1f}  çarpıklık (skew)={amt.skew():.2f}")
print(f"  Std yöntemi (μ±3σ): [{mu - 3*sigma:.1f}, {mu + 3*sigma:.1f}]  → aykırı: {((amt < mu-3*sigma) | (amt > mu+3*sigma)).sum()}")
print(f"  IQR (k=1.5)       : [{q1 - 1.5*iqr:.1f}, {q3 + 1.5*iqr:.1f}]  → aykırı: {((amt < q1-1.5*iqr) | (amt > q3+1.5*iqr)).sum()}")
log_amt = np.log(amt)
print(f"  log dönüşümünden sonra çarpıklık: {log_amt.skew():.2f}  (0'a yakın = simetrik)")

# Grafik: ham ve log histogram + fraud/normal ayrımlı boxplot
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
axes[0].hist(amt, bins=60, color="steelblue", edgecolor="black")
axes[0].set_title(f"TransactionAmt (raw), skew={amt.skew():.2f}")
axes[1].hist(log_amt, bins=60, color="seagreen", edgecolor="black")
axes[1].set_title(f"log(TransactionAmt), skew={log_amt.skew():.2f}")
axes[2].boxplot([log_amt[train.isFraud == 0], log_amt[train.isFraud == 1]], vert=False)
axes[2].set_yticks([1, 2], ["Normal", "Fraud"])
axes[2].set_title("log(TransactionAmt) by class")
plt.savefig(f"{FIG_DIR}/06_transaction_amt.png", dpi=120, bbox_inches="tight")
plt.close()

# %% ADIM 8 - Duplicate ve çelişkili örnek kontrolü (Week 3 / Week 5)
print("\n=== DUPLICATE KONTROLLERİ ===")
print("Tekrar eden TransactionID:", train.TransactionID.duplicated().sum())
# Özellikler birebir aynı mı? (ID ve zaman hariç: onlar her işlemde zaten farklı)
dup_rows = train.duplicated(subset=features, keep=False)
print("Özellikleri birebir aynı olan satır sayısı:", dup_rows.sum())
# Çelişkili örnek: özellikler aynı ama etiket farklı
if dup_rows.any():
    n_labels = train[dup_rows].groupby(features, observed=True, dropna=False)["isFraud"].nunique()
    print("Aynı özelliklere sahip ama etiketi farklı (çelişkili) grup sayısı:", (n_labels > 1).sum())

# %% ADIM 9 - Geçerlilik (validity) kontrolleri
print("\n=== GEÇERLİLİK KONTROLLERİ ===")
print("TransactionAmt <= 0 olan işlem:", (train.TransactionAmt <= 0).sum())
c_cols = [c for c in num_cols if c.startswith("C")]
print("Negatif değer içeren C (sayım) sütunu:", [c for c in c_cols if (train[c] < 0).any()])
d_cols = [c for c in num_cols if c.startswith("D")]
for c in d_cols:
    neg = (train[c] < 0).sum()
    if neg > 0:
        print(f"  {c}: {neg} negatif değer (min={train[c].min():.0f}), bunların fraud oranı "
              f"%{100 * train.loc[train[c] < 0, 'isFraud'].mean():.1f}")

# %% ADIM 10 - Tek değerli / düşük varyanslı sütunlar (Week 3: zero-variance predictors)
nunique = train[features].nunique()
print("\nTek değerli (nunique=1) sütun:", nunique[nunique == 1].index.tolist())
# En sık değerin oranı %99'dan fazlaysa sütun neredeyse sabittir
top_share = {c: train[c].value_counts(normalize=True, dropna=True).iloc[0] for c in features}
near_const = {c: round(100 * v, 2) for c, v in top_share.items() if v > 0.99}
print("En sık değeri %99'dan fazla olan (neredeyse sabit) sütunlar:", near_const)

# %% ADIM 11 - Kategorik sütunların kardinalitesi → encoding planı
card = train[cat_cols].nunique().sort_values(ascending=False)
print("\nKategorik sütunlarda farklı değer sayısı:")
print("  Yüksek (>50)  :", card[card > 50].to_dict())
print("  Orta (11-50)  :", card[(card > 10) & (card <= 50)].to_dict())
print("  Düşük (<=10)  :", card[card <= 10].to_dict())

# %% ADIM 12 - Önemli kategorilerde fraud oranı (sunum hikâyesi için)
def fraud_rate_by(col, top=8):
    """Bir kategorik sütunun en sık 'top' değeri için işlem sayısı ve fraud oranı."""
    t = train.groupby(col, observed=True)["isFraud"].agg(islem="size", fraud_orani="mean")
    t = t.sort_values("islem", ascending=False).head(top)
    t["fraud_orani"] = (100 * t["fraud_orani"]).round(1)
    return t

for col in ["ProductCD", "DeviceType", "card4", "card6", "P_emaildomain", "id_31", "id_30"]:
    print(f"\n--- {col} ---")
    print(fraud_rate_by(col).to_string())

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
for ax, col in zip(axes.ravel(), ["ProductCD", "DeviceType", "card6", "P_emaildomain"]):
    t = fraud_rate_by(col)
    ax.barh(t.index.astype(str), t["fraud_orani"], color="firebrick", edgecolor="black")
    ax.axvline(100 * train.isFraud.mean(), color="black", linestyle="--", label="overall rate")
    ax.set_title(f"{col}: fraud rate (%)")
    ax.invert_yaxis()
    ax.legend()
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/07_fraud_rate_by_category.png", dpi=120, bbox_inches="tight")
plt.close()
print("\nGrafikler kaydedildi:", FIG_DIR)
