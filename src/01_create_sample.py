# %% [markdown]
# # 01 - Çalışma örnekleminin oluşturulması
# Ham IEEE-CIS verisinden, projenin kısıtlarını sağlayan 50.000 satırlık örneklemi oluşturur.
# Bu aşamada eksik değer doldurma, ölçekleme veya encoding YAPILMAZ (data leakage olmaması için
# bunlar train/test ayrımından sonra yapılacak).

# %% ADIM 0 - Kütüphaneler ve ayarlar
import pandas as pd

RAW_DIR = "data/raw"
OUT_FILE = "data/processed/sample_identity_50k.parquet"
SAMPLE_SIZE = 50_000     # örneklem büyüklüğü
MAX_MISSING = 0.90       # bu orandan fazla eksik olan sütunlar atılır
RANDOM_STATE = 42        # rastgeleliği sabitler: herkes aynı örneklemi elde eder

# %% ADIM 1 - Verileri oku ve birleştir
# İşlem tablosu: her satır bir ödeme işlemi.  Kimlik tablosu: işlemin yapıldığı cihaz/tarayıcı bilgisi.
transaction = pd.read_csv(f"{RAW_DIR}/train_transaction.csv")
identity = pd.read_csv(f"{RAW_DIR}/train_identity.csv")
print("İşlem tablosu:", transaction.shape)
print("Kimlik tablosu:", identity.shape)

# how="inner": sadece İKİ tabloda da bulunan işlemler kalır
# → yani yalnızca kimlik bilgisi olan işlemler (B seçeneği)
df = transaction.merge(identity, on="TransactionID", how="inner")
print("Birleşik tablo:", df.shape)

# Belleği boşalt: ham tablolara artık ihtiyacımız yok
del transaction, identity

# %% ADIM 2 - Aday sütunlar
# Kategorik sütunlar: Vesta'nın (veriyi sağlayan şirket) resmi açıklamasına göre kategorik olanlar.
# card1, addr1 gibi bazıları sayı gibi görünür ama aslında KOD'dur (Week 2: gender = 1/2 örneği).
candidate_cat = (
    ["ProductCD"]                                   # ürün kodu
    + [f"card{i}" for i in range(1, 7)]             # kart bilgileri (tür, banka, ülke...)
    + ["addr1", "addr2"]                            # fatura adresi (bölge, ülke)
    + ["P_emaildomain", "R_emaildomain"]            # alıcı / satıcı e-posta alan adı
    + [f"M{i}" for i in range(1, 10)]               # eşleşme bilgileri (T/F)
    + ["DeviceType", "DeviceInfo"]                  # cihaz türü ve modeli
    + [f"id_{i}" for i in range(12, 39)]            # kimlik/tarayıcı bilgileri (id_12 - id_38)
)

# Sayısal sütunlar: anlamı bilinen gruplar seçildi.
# 339 adet anonim V sütunu alınmadı: anlamları bilinmiyor ve büyük kısmı birbirinin
# neredeyse kopyası (Week 3: redundant / yüksek korelasyonlu özellikler).
candidate_num = (
    ["TransactionAmt"]                              # işlem tutarı (USD)
    + [f"C{i}" for i in range(1, 15)]               # sayımlar (ör. karta bağlı adres sayısı)
    + ["D1", "D2", "D3", "D4", "D10", "D11", "D15"] # zaman farkları (gün)
    + ["dist1"]                                     # mesafe
    + [f"id_{i:02d}" for i in range(1, 12)]         # sayısal kimlik bilgileri (id_01 - id_11)
)

# %% ADIM 3 - Çok eksik sütunları at
# Her sütunun eksik oranı: isna() → True/False, mean() → True'ların oranı
missing_ratio = df.isna().mean()

dropped = [c for c in candidate_cat + candidate_num if missing_ratio[c] > MAX_MISSING]
cat_cols = [c for c in candidate_cat if missing_ratio[c] <= MAX_MISSING]
num_cols = [c for c in candidate_num if missing_ratio[c] <= MAX_MISSING]

print(f"%{MAX_MISSING*100:.0f}'dan fazla eksik olduğu için atılan {len(dropped)} sütun:", dropped)
print(f"Kalan: {len(cat_cols)} kategorik + {len(num_cols)} sayısal = {len(cat_cols) + len(num_cols)} özellik")

# Yardımcı sütunlar: modele GİRMEZ
#   TransactionID → satırın kimliği,  TransactionDT → zamana göre bölme için,  isFraud → hedef
helper_cols = ["TransactionID", "TransactionDT", "isFraud"]
df = df[helper_cols + cat_cols + num_cols]

# %% ADIM 4 - Tabakalı (stratified) örneklem
# Fraud ve normal işlemlerden AYNI ORANDA örnek alınır → fraud oranı örneklemde korunur.
# groupby("isFraud") veriyi iki gruba ayırır, sample(frac=...) her gruptan aynı oranda satır seçer.
frac = SAMPLE_SIZE / len(df)
sample = df.groupby("isFraud").sample(frac=frac, random_state=RANDOM_STATE)

# Satırları zamana göre sırala (ileride zamana göre train/test ayrımı yapacağız)
sample = sample.sort_values("TransactionDT").reset_index(drop=True)

print(f"Fraud oranı → tam veri: %{100 * df.isFraud.mean():.2f}  |  örneklem: %{100 * sample.isFraud.mean():.2f}")

# %% ADIM 5 - Kategorik sütunların türünü düzelt
# a) Sayı ile kodlanmış kategorileri METNE çevir: card1 = 1234.0  →  "1234"
#    Neden? 1234 bir etikettir, sayı değil (ortalaması alınamaz). Ayrıca Parquet, sayı değerli
#    kategorileri okurken tekrar float'a çeviriyor; metin olunca category türü korunuyor.
#    astype("Int64"): 1234.0 → 1234 (ondalığı atar, NaN'ı korur),  astype("string"): 1234 → "1234"
numeric_coded = [c for c in cat_cols if pd.api.types.is_numeric_dtype(sample[c])]
print("Metne çevrilen sayı kodlu kategorik sütunlar:", numeric_coded)
sample = sample.astype({c: "Int64" for c in numeric_coded}).astype({c: "string" for c in numeric_coded})

# b) astype("category"): sütunun sayı değil KATEGORİ olduğunu belirtir (Week 2'deki nutri örneği).
#    Sözlük = {sütun adı: yeni tür}. Eksik değerler (NaN) etkilenmez, NaN olarak kalır.
sample = sample.astype({c: "category" for c in cat_cols})

# Kontrol: bütün kategorik sütunlar gerçekten category türünde mi?
assert all(sample[c].dtype == "category" for c in cat_cols), "category'ye dönüşmeyen sütun var!"

# %% ADIM 6 - Kısıt kontrolleri
features = cat_cols + num_cols
counts = sample.isFraud.value_counts()

print("\n=== KISIT KONTROLLERİ ===")
checks = {
    "Satır >= 20.000": len(sample) >= 20_000,
    "Özellik >= 20": len(features) >= 20,
    "Kategorik oranı >= %30": len(cat_cols) / len(features) >= 0.30,
    "Eksik veri >= %5": sample[features].isna().mean().mean() >= 0.05,
    "Dengesizlik >= 1:3": counts[0] / counts[1] >= 3,
}
print(f"Satır: {len(sample)}")
print(f"Özellik: {len(features)}  (kategorik {len(cat_cols)} = %{100 * len(cat_cols) / len(features):.1f})")
print(f"Toplam eksik veri: %{100 * sample[features].isna().mean().mean():.1f}")
print(f"Sınıflar: normal {counts[0]}, fraud {counts[1]}  →  oran 1:{counts[0] / counts[1]:.1f}")
for name, ok in checks.items():
    print(("✅ " if ok else "❌ ") + name)

# %% ADIM 7 - Kaydet
# Parquet: CSV'den farklı olarak sütun türlerini (category) korur, daha küçük ve hızlıdır.
sample.to_parquet(OUT_FILE, index=False)
print(f"\nKaydedildi: {OUT_FILE}")
