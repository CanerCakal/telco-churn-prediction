# Telco Müşteri Ayrılma (Churn) Tahmini

Türkiye Yapay Zeka Akademisi — Makine Öğrenmesi Final Ödevi

## Projenin Amacı

Bir telekom şirketinin müşteri verilerini kullanarak, bir müşterinin aboneliğini iptal edip etmeyeceğini (churn) tahmin eden bir **ikili sınıflandırma** modeli geliştirmek. Proje; veri inceleme, veri ön işleme, öznitelik mühendisliği, model karşılaştırma, çapraz doğrulama, hiperparametre ayarlama ve sonuç yorumlama adımlarını uçtan uca kapsar.

Churn tahmini, elde tutma kampanyalarının doğru müşteriye yönlendirilmesini sağladığı için sektörde doğrudan iş değeri olan klasik bir makine öğrenmesi problemidir.

## Veri Seti

**IBM Telco Customer Churn** — 7043 satır, 21 sütun
Kaynak: [IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d)

- Demografik bilgiler (cinsiyet, yaş grubu, partner/bakmakla yükümlü olunan kişi)
- Abonelik bilgileri (süre, sözleşme tipi, ödeme yöntemi, fatura tutarları)
- Alınan hizmetler (internet tipi, güvenlik, yedekleme, teknik destek, TV/film)
- Hedef değişken: `Churn` (Yes / No) — churn oranı ~%26.5 (dengesiz sınıf)

Veri dosyası `data/telco_customer_churn.csv` olarak repoda mevcuttur.

## Nasıl Çalıştırılır

```bash
pip install -r requirements.txt
python churn_prediction.py
```

Tüm adımlar tek dosyada, numaralandırılmış bölümler halinde çalışır ve çıktılar terminale yazdırılır.

## İzlenen Adımlar

1. Veri yükleme ve temel inceleme (boyut, tipler, istatistikler)
2. Eksik değer temizliği (`TotalCharges` içindeki gizli boşluk değerleri tespit edilip tenure=0 müşteriler için mantıksal olarak 0 ile dolduruldu)
3. Encoding (binary sütunlar 1/0, çok değerli sütunlar one-hot)
4. Aykırı değer incelemesi (IQR — aykırı değer bulunmadı, yorumlama yaklaşımı seçildi)
5. Öznitelik mühendisliği: `ortalama_aylik_harcama`, `ek_hizmet_sayisi`, `yeni_musteri`
6. Öznitelik seçimi (hedef ile korelasyon analizi, düşük korelasyonlular elendi)
7. %60 train / %20 validation / %20 test ayrımı (`stratify` ile)
8. 4 model eğitimi: Logistic Regression, KNN, Decision Tree, Random Forest (ölçekleme, veri sızıntısını önlemek için `Pipeline` içinde)
9. Validation üzerinde F1 temelli karşılaştırma
10. En iyi model için `GridSearchCV` ile hiperparametre ayarlama (5 katlı stratified CV)
11. Test kümesinde nihai değerlendirme ve katsayı temelli açıklanabilirlik yorumu

## Sonuç Özeti

Validation karşılaştırmasında en iyi model **Logistic Regression** oldu ve `GridSearchCV` sonrası test kümesinde şu sonuçlara ulaştı:

| Metrik | Değer |
|---|---|
| Accuracy | 0.742 |
| Precision | 0.509 |
| Recall | **0.797** |
| F1-score | 0.621 |

`class_weight="balanced"` tercihi sayesinde model, ayrılan müşterilerin ~%80'ini yakalamaktadır. Churn probleminde ayrılacak müşteriyi kaçırmanın maliyeti, sadık müşteriye gereksiz kampanya yapmaktan yüksek olduğu için recall öncelikli bu denge bilinçli bir tercihtir.

Katsayı analizine göre churn'ü en çok artıran etkenler: **fiber optik internet, ilk yıl içinde olmak (yeni müşteri), elektronik çek ile ödeme**. En çok azaltanlar: **uzun süreli sözleşme ve yüksek abonelik süresi**. Bu bulgu, elde tutma kampanyalarının öncelikle ilk yılındaki aydan aya sözleşmeli müşterilere odaklanması gerektiğini gösterir.

**Sınırlılıklar:** Veri tek bir dönemin fotoğrafıdır (zaman boyutu yok), müşteri memnuniyeti gibi dış etkenler içermez ve precision görece düşüktür; gerçek bir kampanyada karar eşiği iş maliyetine göre yeniden ayarlanmalıdır.
