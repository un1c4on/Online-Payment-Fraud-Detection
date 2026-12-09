# %% [markdown]
# # 02 - Zamana göre train / test ayrımı
# İlk %80'lik zaman dilimi → train, son %20 → test.
# Neden zamana göre? Model gerçekte GEÇMİŞ veriyle eğitilip GELECEKTEKİ işlemleri tahmin eder.
# Rastgele ayırırsak model "gelecekten" öğrenir ve sonuçlar olduğundan iyi görünür (data leakage).
# ÖNEMLİ: Bundan sonraki bütün analizler ve fit işlemleri (imputer, scaler, SMOTE...) sadece TRAIN'de yapılır.

# %% ADIM 0 - Ayarlar
import pandas as pd

IN_FILE = "data/processed/sample_identity_50k.parquet"
TRAIN_FILE = "data/processed/train.parquet"
TEST_FILE = "data/processed/test.parquet"
TRAIN_RATIO = 0.80

# %% ADIM 1 - Oku ve zamana göre sırala
df = pd.read_parquet(IN_FILE)
df = df.sort_values("TransactionDT").reset_index(drop=True)   # emin olmak için tekrar sırala

# %% ADIM 2 - Kesim noktasını bul ve ayır
# Kesim noktası: sıralı verideki %80'inci satır. Bu satırdan önceki her şey train.
cut = int(len(df) * TRAIN_RATIO)
train = df.iloc[:cut]      # ilk %80  (iloc: satır numarasına göre seçim)
test = df.iloc[cut:]       # son %20

# %% ADIM 3 - Kontroller
day = 86400   # TransactionDT saniye cinsinden → güne çevirmek için
print(f"Train: {len(train)} satır, gün {train.TransactionDT.min()/day:.0f} - {train.TransactionDT.max()/day:.0f}, "
      f"fraud oranı %{100 * train.isFraud.mean():.2f}")
print(f"Test : {len(test)} satır, gün {test.TransactionDT.min()/day:.0f} - {test.TransactionDT.max()/day:.0f}, "
      f"fraud oranı %{100 * test.isFraud.mean():.2f}")

# Zaman çakışması olmamalı: train'in son işlemi, test'in ilk işleminden önce olmalı
assert train.TransactionDT.max() <= test.TransactionDT.min(), "Train ve test zamanları çakışıyor!"
# Aynı işlem iki tarafta birden olmamalı
assert len(set(train.TransactionID) & set(test.TransactionID)) == 0, "Ortak TransactionID var!"
print("✅ Zaman çakışması yok, ortak işlem yok")

# %% ADIM 4 - Kaydet
train.to_parquet(TRAIN_FILE, index=False)
test.to_parquet(TEST_FILE, index=False)
print(f"Kaydedildi: {TRAIN_FILE}, {TEST_FILE}")
