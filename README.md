# Müşteri Ayrılma (Churn) Tahmini - Makine Öğrenmesi Ara Ödev

Türkiye Yapay Zeka Akademisi - Mert Uslu

## Projenin amacı
Bir müşterinin aboneliği bırakıp bırakmayacağını (churn: 0 = kalır, 1 = ayrılır) tahmin etmek. Derste işlediğimiz temel makine öğrenmesi akışını tek bir Python dosyasında uyguladım.

## Veri seti
Derste paylaşılan veri elimde olmadığı için kod içinde 300 satırlık bir veri seti oluşturdum (`musteri_verisi.csv` olarak da kaydediliyor).
Sütunlar: `yas, gelir, abonelik_suresi, destek_talebi_sayisi, sehir, uyelik_tipi, churn`

## Yapılan adımlar
- Veri inceleme (ilk satırlar, boyut, churn dağılımı)
- Eksik değer doldurma (gelir → medyan, şehir → mod)
- Yeni öznitelikler: `destek_talebi_var_mi`, `abonelik_yili`
- One-Hot Encoding (şehir, üyelik tipi)
- Train / Validation / Test = %60 / %20 / %20 (stratify ile)
- StandardScaler ile ölçekleme (sadece train'e fit)
- Modeller: Logistic Regression, KNN, Decision Tree (bonus)
- Validation F1-score'a göre model seçimi, test setinde confusion matrix, accuracy, precision, recall, F1

## Nasıl çalıştırılır
```
pip install -r requirements.txt
python churn_tahmini.py
```

## Sonuç ve yorum
| Model | Val. Accuracy | Val. F1 |
|---|---|---|
| Logistic Regression | 0.850 | 0.836 |
| KNN | 0.783 | 0.745 |
| Decision Tree | 0.850 | 0.852 |

Validation'da en iyi F1'i Decision Tree verdi ve test setinde **accuracy 0.77, F1 0.75** aldı. Logistic Regression da çok yakın sonuç verdi çünkü veriyi doğrusal bir kurala göre oluşturmuştum. KNN, one-hot sütunlar ve az veri yüzünden geride kaldı. Veri küçük olduğu için validation ve test sonuçları arasında biraz fark oluştu.
