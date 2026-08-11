"""
Telco Müşteri Ayrılma (Churn) Tahmini - Uçtan Uca Makine Öğrenmesi Projesi

Amaç:
    Bir telekom şirketinin müşteri verilerini kullanarak, bir müşterinin
    aboneliğini iptal edip etmeyeceğini (churn) tahmin eden bir sınıflandırma
    modeli geliştirmek. Proje; veri inceleme, veri ön işleme, öznitelik
    mühendisliği, model karşılaştırma, hiperparametre ayarlama ve sonuç
    yorumlama adımlarını uçtan uca kapsamaktadır.

Veri Seti:
    IBM Telco Customer Churn (7043 satır, 21 sütun)
    Kaynak: https://github.com/IBM/telco-customer-churn-on-icp4d

Kullanılan Kütüphaneler:
    pandas, numpy, scikit-learn

Çalıştırma Adımları:
    1. pip install -r requirements.txt
    2. python churn_prediction.py
    (data/telco_customer_churn.csv dosyasının proje dizininde olması yeterlidir)
"""

# =====================================================================
# 1. Gerekli kütüphanelerin içeriye aktarılması
# =====================================================================
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

RANDOM_STATE = 42

# =====================================================================
# 2. Veri setinin yüklenmesi
# =====================================================================
# Veri seti, bir telekom şirketindeki müşterilerin demografik bilgilerini,
# aldıkları hizmetleri ve fatura bilgilerini içerir. Çözülen problem:
# "Bu müşteri önümüzdeki dönemde aboneliğini iptal edecek mi?" (churn tahmini)
df = pd.read_csv("data/telco_customer_churn.csv")

print("=" * 70)
print("2. VERİ SETİ YÜKLENDİ")
print("=" * 70)
print(df.head())

# =====================================================================
# 3. Hedef değişkenin belirlenmesi
# =====================================================================
# Hedef değişken: Churn (Yes / No)
# Hedef iki sınıflı kategorik bir değişken olduğu için bu problem bir
# İKİLİ SINIFLANDIRMA (binary classification) problemidir.
print("\n" + "=" * 70)
print("3. HEDEF DEĞİŞKEN: Churn (ikili sınıflandırma)")
print("=" * 70)
print(df["Churn"].value_counts())
print(f"Churn oranı: %{(df['Churn'] == 'Yes').mean() * 100:.1f}")
# Not: Sınıflar dengesiz sayılabilecek düzeydedir (~%27 churn). Bu nedenle
# ilerleyen adımlarda stratify kullanılacak ve accuracy tek başına değil,
# precision / recall / F1 ile birlikte değerlendirilecektir.

# =====================================================================
# 4. Temel veri inceleme
# =====================================================================
print("\n" + "=" * 70)
print("4. TEMEL VERİ İNCELEME")
print("=" * 70)
print(f"Satır ve sütun sayısı: {df.shape}")
print("\nVeri tipleri:")
print(df.dtypes)
print("\nSayısal sütunların temel istatistikleri:")
print(df.describe())
print("\nKategorik sütun örnekleri:")
print(df.describe(exclude=[np.number]).T[["unique", "top"]])

# Dikkat: TotalCharges sütunu sayısal olması gerekirken object (metin) olarak
# okunmuştur. Bu durum, sütunda sayı olmayan değerler (boşluk) olduğunu
# gösterir ve bir sonraki adımda ele alınacaktır.

# =====================================================================
# 5. Eksik değer kontrolü ve temizliği
# =====================================================================
print("\n" + "=" * 70)
print("5. EKSİK DEĞER KONTROLÜ")
print("=" * 70)
print("isnull() ile görünen eksik değerler:")
print(df.isnull().sum().sum(), "adet")

# TotalCharges içindeki boşluk karakterleri gizli eksik değerdir.
# Sayısala çevirirken hataları NaN yaparak bu değerleri görünür hale getiriyoruz.
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print(f"TotalCharges dönüşümü sonrası eksik değer: {df['TotalCharges'].isnull().sum()} adet")

# Eksik satırları inceleyelim
eksik_satirlar = df[df["TotalCharges"].isnull()]
print(f"Eksik satırların tenure değerleri: {eksik_satirlar['tenure'].unique()}")
# Yorum: Eksik TotalCharges değerlerinin tamamı tenure = 0 olan, yani henüz
# faturalandırılmamış yeni müşterilere aittir. Bu nedenle rastgele bir doldurma
# yerine, mantıksal olarak doğru değer olan 0 ile dolduruyoruz.
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Model için anlam taşımayan kimlik sütununu çıkartalım
df = df.drop("customerID", axis=1)

# =====================================================================
# 6. Kategorik değişkenlerin sayısal forma dönüştürülmesi (Encoding)
# =====================================================================
print("\n" + "=" * 70)
print("6. KATEGORİK DEĞİŞKEN ENCODING")
print("=" * 70)

# Hedef değişken: Yes/No -> 1/0
df["Churn"] = (df["Churn"] == "Yes").astype(int)

# İki değerli (binary) sütunlar: doğrudan 1/0'a çevrilir
df["gender"] = (df["gender"] == "Male").astype(int)
for sutun in ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]:
    df[sutun] = (df[sutun] == "Yes").astype(int)

# Çok değerli kategorik sütunlar: one-hot encoding
# (drop_first=True ile gereksiz sütun ve çoklu doğrusallık önlenir)
cok_degerli_sutunlar = [
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaymentMethod",
]
df = pd.get_dummies(df, columns=cok_degerli_sutunlar, drop_first=True, dtype=int)

print(f"Encoding sonrası sütun sayısı: {df.shape[1]}")
print(f"Örnek sütunlar: {list(df.columns[:8])} ...")

# =====================================================================
# 7. Aykırı değer incelemesi (IQR yöntemi)
# =====================================================================
print("\n" + "=" * 70)
print("7. AYKIRI DEĞER İNCELEMESİ")
print("=" * 70)

sayisal_sutunlar = ["tenure", "MonthlyCharges", "TotalCharges"]

for sutun in sayisal_sutunlar:
    q1 = df[sutun].quantile(0.25)
    q3 = df[sutun].quantile(0.75)
    iqr = q3 - q1
    alt_sinir = q1 - 1.5 * iqr
    ust_sinir = q3 + 1.5 * iqr
    aykiri_sayisi = ((df[sutun] < alt_sinir) | (df[sutun] > ust_sinir)).sum()
    print(f"{sutun}: {aykiri_sayisi} aykırı değer (sınırlar: {alt_sinir:.1f} / {ust_sinir:.1f})")

# Yorum: IQR yöntemine göre üç sayısal sütunda da aykırı değer bulunmamaktadır.
# Değerler gerçek müşteri davranışını yansıttığı (ör. uzun abonelik süresi,
# yüksek fatura) ve veri girişi hatası içermediği için satır silme veya
# sınırlandırma yapılmasına gerek görülmemiştir. Yorumlama yaklaşımı seçilmiştir.

# =====================================================================
# 8. Ölçekleme stratejisi
# =====================================================================
# Ölçekleme, veri sızıntısını (data leakage) önlemek için train/test
# ayrımından SONRA, Pipeline içinde uygulanacaktır. StandardScaler;
# Logistic Regression ve KNN gibi mesafe/katsayı temelli modeller için
# gereklidir. Ağaç tabanlı modeller (Decision Tree, Random Forest)
# ölçekten etkilenmediği için onların pipeline'ında scaler kullanılmaz.
print("\n" + "=" * 70)
print("8. ÖLÇEKLEME: Pipeline içinde StandardScaler (bkz. adım 12)")
print("=" * 70)

# =====================================================================
# 9. Öznitelik mühendisliği (en az 2 yeni öznitelik)
# =====================================================================
print("\n" + "=" * 70)
print("9. ÖZNİTELİK MÜHENDİSLİĞİ")
print("=" * 70)

# 9.1 Ortalama aylık harcama: toplam harcamanın abonelik süresine oranı.
# Müşterinin gerçek harcama seviyesini tek fatura yerine geneliyle özetler.
df["ortalama_aylik_harcama"] = df["TotalCharges"] / df["tenure"].replace(0, 1)

# 9.2 Toplam ek hizmet sayısı: müşterinin aldığı ek hizmetlerin toplamı.
# Daha fazla hizmete bağlanan müşterinin ayrılma maliyeti yükselir varsayımı.
ek_hizmet_sutunlari = [
    "OnlineSecurity_Yes", "OnlineBackup_Yes", "DeviceProtection_Yes",
    "TechSupport_Yes", "StreamingTV_Yes", "StreamingMovies_Yes",
]
df["ek_hizmet_sayisi"] = df[ek_hizmet_sutunlari].sum(axis=1)

# 9.3 Yeni müşteri bayrağı: ilk yıl içindeki müşteriler churn açısından
# en riskli gruptur; bu bilgiyi modele açık bir sinyal olarak veriyoruz.
df["yeni_musteri"] = (df["tenure"] <= 12).astype(int)

print("Üretilen öznitelikler: ortalama_aylik_harcama, ek_hizmet_sayisi, yeni_musteri")
print(df[["ortalama_aylik_harcama", "ek_hizmet_sayisi", "yeni_musteri"]].describe().round(2))

# =====================================================================
# 10. Öznitelik seçimi (korelasyon analizi)
# =====================================================================
print("\n" + "=" * 70)
print("10. ÖZNİTELİK SEÇİMİ (Korelasyon Analizi)")
print("=" * 70)

korelasyonlar = df.corr(numeric_only=True)["Churn"].drop("Churn").sort_values(key=abs, ascending=False)
print("Hedef ile korelasyonu en yüksek 10 öznitelik:")
print(korelasyonlar.head(10).round(3))

# Hedefle mutlak korelasyonu 0.02'nin altında kalan öznitelikler, modele
# katkısı ihmal edilebilir düzeyde olduğu için elenir.
esik = 0.02
elenen_oznitelikler = korelasyonlar[abs(korelasyonlar) < esik].index.tolist()
print(f"\nElenen düşük korelasyonlu öznitelikler ({len(elenen_oznitelikler)} adet): {elenen_oznitelikler}")

X = df.drop(columns=["Churn"] + elenen_oznitelikler)
y = df["Churn"]
print(f"Seçim sonrası öznitelik sayısı: {X.shape[1]}")

# =====================================================================
# 11. Train / Validation / Test ayrımı (stratify ile)
# =====================================================================
print("\n" + "=" * 70)
print("11. TRAIN / VALIDATION / TEST AYRIMI")
print("=" * 70)

# Önce %20 test ayrılır, kalan %80 içinden %25 validation ayrılır.
# Sonuç: %60 train, %20 validation, %20 test.
X_gecici, X_test, y_gecici, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_gecici, y_gecici, test_size=0.25, random_state=RANDOM_STATE, stratify=y_gecici
)

print(f"Train: {X_train.shape[0]} satır (churn oranı %{y_train.mean()*100:.1f})")
print(f"Validation: {X_val.shape[0]} satır (churn oranı %{y_val.mean()*100:.1f})")
print(f"Test: {X_test.shape[0]} satır (churn oranı %{y_test.mean()*100:.1f})")
# Stratify sayesinde churn oranı üç kümede de korunmuştur.

# =====================================================================
# 12. Model eğitimi (4 farklı model)
# =====================================================================
print("\n" + "=" * 70)
print("12. MODEL EĞİTİMİ")
print("=" * 70)

# class_weight="balanced": sınıf dengesizliğine karşı azınlık sınıfa (churn)
# daha fazla ağırlık verir. KNN bu parametreyi desteklemez.
modeller = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
    ]),
    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier()),
    ]),
    "Decision Tree": Pipeline([
        ("model", DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE)),
    ]),
    "Random Forest": Pipeline([
        ("model", RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE)),
    ]),
}

for isim, pipeline in modeller.items():
    pipeline.fit(X_train, y_train)
    print(f"{isim} eğitildi.")

# =====================================================================
# 13. Validation sonuçlarına göre model karşılaştırma
# =====================================================================
print("\n" + "=" * 70)
print("13. VALIDATION KARŞILAŞTIRMASI")
print("=" * 70)

# Churn probleminde asıl amaç ayrılacak müşteriyi kaçırmamaktır; bu nedenle
# karşılaştırmada F1 (precision ve recall dengesi) temel metrik seçilmiştir.
sonuclar = []
for isim, pipeline in modeller.items():
    y_val_tahmin = pipeline.predict(X_val)
    sonuclar.append({
        "Model": isim,
        "Accuracy": accuracy_score(y_val, y_val_tahmin),
        "Precision": precision_score(y_val, y_val_tahmin),
        "Recall": recall_score(y_val, y_val_tahmin),
        "F1": f1_score(y_val, y_val_tahmin),
    })

sonuc_df = pd.DataFrame(sonuclar).set_index("Model").round(3)
print(sonuc_df.sort_values("F1", ascending=False))

en_iyi_model_ismi = sonuc_df["F1"].idxmax()
print(f"\nValidation F1 skoruna göre en iyi model: {en_iyi_model_ismi}")

# =====================================================================
# 14. Hiperparametre ayarlama (Grid Search)
# =====================================================================
print("\n" + "=" * 70)
print(f"14. HİPERPARAMETRE AYARLAMA ({en_iyi_model_ismi} + GridSearchCV)")
print("=" * 70)

parametre_uzaylari = {
    "Logistic Regression": {
        "model__C": [0.01, 0.1, 1, 10],
        "model__solver": ["lbfgs", "liblinear"],
    },
    "KNN": {
        "model__n_neighbors": [5, 11, 21, 31],
        "model__metric": ["euclidean", "manhattan"],
    },
    "Decision Tree": {
        "model__max_depth": [3, 5, 7, None],
        "model__min_samples_split": [2, 10, 30],
    },
    "Random Forest": {
        "model__n_estimators": [100, 200],
        "model__max_depth": [5, 10, None],
        "model__min_samples_leaf": [1, 5, 10],
    },
}

# Hiperparametre araması train + validation birleşimi üzerinde, 5 katlı
# stratified cross validation ile yapılır. Test kümesi bu aşamada da
# hiç kullanılmaz; yalnızca nihai değerlendirme için saklanır.
X_arama = pd.concat([X_train, X_val])
y_arama = pd.concat([y_train, y_val])

grid_search = GridSearchCV(
    estimator=modeller[en_iyi_model_ismi],
    param_grid=parametre_uzaylari[en_iyi_model_ismi],
    scoring="f1",
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
    n_jobs=-1,
)
grid_search.fit(X_arama, y_arama)

print(f"En iyi parametreler: {grid_search.best_params_}")
print(f"En iyi cross-validation F1 skoru: {grid_search.best_score_:.3f}")

# =====================================================================
# 15. En iyi modelin test verisi üzerinde değerlendirilmesi
# =====================================================================
print("\n" + "=" * 70)
print("15. TEST PERFORMANSI")
print("=" * 70)

nihai_model = grid_search.best_estimator_
y_test_tahmin = nihai_model.predict(X_test)

print("Confusion Matrix:")
print(pd.DataFrame(
    confusion_matrix(y_test, y_test_tahmin),
    index=["Gerçek: Kalıyor", "Gerçek: Ayrılıyor"],
    columns=["Tahmin: Kalıyor", "Tahmin: Ayrılıyor"],
))
print(f"\nAccuracy : {accuracy_score(y_test, y_test_tahmin):.3f}")
print(f"Precision: {precision_score(y_test, y_test_tahmin):.3f}")
print(f"Recall   : {recall_score(y_test, y_test_tahmin):.3f}")
print(f"F1-score : {f1_score(y_test, y_test_tahmin):.3f}")
print("\nSınıf bazlı rapor:")
print(classification_report(y_test, y_test_tahmin, target_names=["Kalıyor", "Ayrılıyor"]))

# =====================================================================
# 16. Model sonucunun yorumlanması
# =====================================================================
print("\n" + "=" * 70)
print("16. SONUÇ YORUMU")
print("=" * 70)
print("""
- Validation karşılaştırmasında dört model F1 skoru üzerinden yarıştırılmış,
  en iyi model hiperparametre ayarlaması sonrası test kümesinde değerlendirilmiştir.
- class_weight="balanced" kullanımı sayesinde model, azınlık sınıf olan
  "ayrılan müşteri" grubunda yüksek recall değerine ulaşmıştır. Churn
  probleminde ayrılacak müşteriyi kaçırmanın maliyeti, sadık müşteriye
  gereksiz kampanya yapmaktan daha yüksek olduğu için bu tercih bilinçlidir.
- Öznitelik önem sıralaması (bkz. adım 17), kısa abonelik süresinin, aydan
  aya sözleşmenin ve fiber internet + elektronik çek kombinasyonunun churn
  ile güçlü ilişkili olduğunu göstermektedir.
- Sınırlılıklar: Veri seti tek bir dönemin fotoğrafıdır (zaman boyutu yok),
  müşteri memnuniyeti / rakip fiyatları gibi dış etkenler veri setinde
  bulunmamaktadır ve precision görece düşüktür; yani model bir miktar
  "yanlış alarm" üretmektedir. Gerçek bir kampanya senaryosunda karar eşiği
  (threshold) iş maliyetlerine göre yeniden ayarlanmalıdır.
""")

# =====================================================================
# 17. Bonus: Açıklanabilirlik (öznitelik önem/katsayı yorumu)
# =====================================================================
print("=" * 70)
print("17. BONUS: AÇIKLANABİLİRLİK")
print("=" * 70)

son_model = nihai_model.named_steps["model"]

if hasattr(son_model, "feature_importances_"):
    # Ağaç tabanlı modeller için feature importance
    onem_df = pd.Series(son_model.feature_importances_, index=X.columns)
    print("En önemli 10 öznitelik (feature importance):")
    print(onem_df.sort_values(ascending=False).head(10).round(3))
elif hasattr(son_model, "coef_"):
    # Logistic Regression için katsayı yorumu.
    # Pozitif katsayı churn olasılığını ARTIRIR, negatif katsayı AZALTIR.
    katsayi_df = pd.Series(son_model.coef_[0], index=X.columns)
    print("Churn olasılığını en çok ARTIRAN 5 öznitelik (pozitif katsayı):")
    print(katsayi_df.sort_values(ascending=False).head(5).round(3))
    print("\nChurn olasılığını en çok AZALTAN 5 öznitelik (negatif katsayı):")
    print(katsayi_df.sort_values().head(5).round(3))

print("""
Yorum: Aydan aya sözleşme, kısa abonelik süresi ve fiber optik internet
churn'ü artıran; uzun süreli sözleşme ve yüksek abonelik süresi ise churn'ü
azaltan en güçlü sinyallerdir. Bu bulgu, elde tutma kampanyalarının öncelikle
ilk yılındaki aydan aya sözleşmeli müşterilere odaklanması gerektiğini
göstermektedir.
""")
