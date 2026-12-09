# %% [markdown]
# # 05 - Yüksek kardinaliteli kategorik sütunlar için frekans kodlaması
# 50'den fazla farklı değeri olan kategorik sütunlarda her kategori, TRAIN'de kaç kez geçtiğiyle değiştirilir.
#   Örnek: P_emaildomain = "gmail.com"  →  P_emaildomain_freq = 15043
# Neden? card1 gibi 4922 kategorili bir sütun one-hot ile 4922 sütuna dönüşür (CTGAN ve modeller için çok büyük).
# Frekans aynı zamanda bilgi taşır: nadir görülen kart/cihaz şüpheli olabilir.
# Frekanslar sadece TRAIN'den öğrenilir; test'te train'de hiç görülmemiş kategori → 0.

# %% ADIM 0 - Ayarlar
import pandas as pd

PROC = "data/processed"
VERSIONS = ["simple", "knn", "mice"]      # 3 MVI versiyonunun hepsine uygulanır
MAX_CATEGORIES = 50                        # bundan fazla farklı değeri olan sütun → frekans kodlaması

# %% ADIM 1 - Hangi sütunlar kodlanacak? (kategorik sütunlar 3 versiyonda aynı, ilkinden bakmak yeterli)
train = pd.read_parquet(f"{PROC}/train_mvi_{VERSIONS[0]}.parquet")
cat_cols = [c for c in train.columns if train[c].dtype == "category"]
n_unique = train[cat_cols].nunique()
high_card = n_unique[n_unique > MAX_CATEGORIES].index.tolist()
low_card = [c for c in cat_cols if c not in high_card]
print(f"Frekans kodlanacak {len(high_card)} sütun:", n_unique[high_card].sort_values(ascending=False).to_dict())
print(f"Kategorik kalan {len(low_card)} sütun (en fazla {n_unique[low_card].max()} farklı değer)")

# %% ADIM 2 - Her versiyon için kodla ve kaydet
for v in VERSIONS:
    train = pd.read_parquet(f"{PROC}/train_mvi_{v}.parquet")
    test = pd.read_parquet(f"{PROC}/test_mvi_{v}.parquet")

    for c in high_card:
        freq = train[c].value_counts()                       # train'de her kategorinin sayısı
        # map: her değeri sözlükteki karşılığıyla değiştirir; sözlükte olmayan (görülmemiş) → NaN → 0
        train[f"{c}_freq"] = train[c].map(freq).astype(float)
        test[f"{c}_freq"] = test[c].map(freq).astype(float).fillna(0)
    unseen = {c: int((test[f"{c}_freq"] == 0).sum()) for c in high_card if (test[f"{c}_freq"] == 0).any()}

    train = train.drop(columns=high_card)
    test = test.drop(columns=high_card)

    # Kontrol: kodlanmış sütunlarda NaN kalmamalı
    freq_cols = [f"{c}_freq" for c in high_card]
    assert train[freq_cols].isna().sum().sum() == 0 and test[freq_cols].isna().sum().sum() == 0

    train.to_parquet(f"{PROC}/train_mvi_{v}_enc.parquet", index=False)
    test.to_parquet(f"{PROC}/test_mvi_{v}_enc.parquet", index=False)
    print(f"{v}: train {train.shape}, test {test.shape} kaydedildi")

print("\nTest'te train'de hiç görülmemiş kategori sayısı (frekans = 0):", unseen)
