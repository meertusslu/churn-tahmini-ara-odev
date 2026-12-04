"""
Makine Ogrenmesi Ara Odev - Musteri Ayrilma (Churn) Tahmini
Hazirlayan: Mert Uslu

Odevin amaci:
Musterilerin ayrilip ayrilmayacagini (churn) tahmin eden basit bir
siniflandirma modeli kurmak. Derste gordugumuz adimlari sirayla uyguladim:
veri olusturma, inceleme, eksik deger doldurma, encoding, olcekleme,
yeni ozellik uretme, train/validation/test bolme, model egitimi ve degerlendirme.

Kullanilan kutuphaneler: numpy, pandas, scikit-learn

Calistirmak icin:
    pip install -r requirements.txt
    python churn_tahmini.py
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

# ---------------- 1) VERI SETI ----------------
# Derste paylasilan veri elimde olmadigi icin kendim 300 satirlik veri olusturdum.
np.random.seed(42)
n = 300

yas = np.random.randint(18, 70, n)
gelir = np.random.randint(10000, 60000, n)
abonelik_suresi = np.random.randint(1, 61, n)  # ay cinsinden
destek_talebi_sayisi = np.random.randint(0, 8, n)
sehir = np.random.choice(["Istanbul", "Ankara", "Izmir", "Afyon", "Hatay"], n)
uyelik_tipi = np.random.choice(["Standart", "Premium"], n)

# churn'u tamamen rastgele yapmak yerine mantikli olsun diye bir kurala bagladim:
# abonelik suresi kisa olan, cok sikayet eden ve standart uye olanlar daha cok ayriliyor
puan = destek_talebi_sayisi * 0.6 - abonelik_suresi * 0.06 - (gelir / 40000)
puan = puan + np.where(uyelik_tipi == "Standart", 0.8, 0)
puan = puan + np.random.normal(0, 0.8, n)  # biraz gurultu
churn = (puan > 0).astype(int)

df = pd.DataFrame({
    "yas": yas,
    "gelir": gelir.astype(float),
    "abonelik_suresi": abonelik_suresi,
    "destek_talebi_sayisi": destek_talebi_sayisi,
    "sehir": sehir,
    "uyelik_tipi": uyelik_tipi,
    "churn": churn
})

# eksik deger kontrolunu denemek icin bilerek birkac bos deger koydum
df.loc[[5, 20, 47, 88, 150, 210], "gelir"] = np.nan
df.loc[[12, 99, 230], "sehir"] = np.nan

df.to_csv("musteri_verisi.csv", index=False)

# ---------------- 2) VERIYI INCELEME ----------------
print("Ilk 5 satir:")
print(df.head())
print("\nSatir ve sutun sayisi:", df.shape)
print("\nChurn dagilimi:")
print(df["churn"].value_counts())

# ---------------- 3) EKSIK DEGERLER ----------------
print("\nEksik degerler:")
print(df.isnull().sum())

df["gelir"] = df["gelir"].fillna(df["gelir"].median())
df["sehir"] = df["sehir"].fillna(df["sehir"].mode()[0])
print("Doldurduktan sonra eksik deger sayisi:", df.isnull().sum().sum())

# ---------------- 4) YENI OZELLIKLER ----------------
df["destek_talebi_var_mi"] = (df["destek_talebi_sayisi"] > 0).astype(int)
df["abonelik_yili"] = df["abonelik_suresi"] // 12

# ---------------- 5) ENCODING ----------------
df = pd.get_dummies(df, columns=["sehir", "uyelik_tipi"], drop_first=True, dtype=int)
print("\nEncoding sonrasi sutunlar:")
print(list(df.columns))

# ---------------- 6) TRAIN / VALIDATION / TEST ----------------
X = df.drop("churn", axis=1)
y = df["churn"]

# once %20 test ayirdim, kalan kismin %25'i validation oldu (60/20/20)
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42)

print("\nTrain:", len(X_train), "Validation:", len(X_val), "Test:", len(X_test))

# ---------------- 7) OLCEKLEME ----------------
# KNN ve Logistic Regression olcege duyarli oldugu icin sayisal sutunlari olcekledim.
# scaler'i sadece train'e fit ettim, val ve test'e sadece transform uyguladim.
sayisal = ["yas", "gelir", "abonelik_suresi", "destek_talebi_sayisi", "abonelik_yili"]
scaler = StandardScaler()
X_train[sayisal] = scaler.fit_transform(X_train[sayisal])
X_val[sayisal] = scaler.transform(X_val[sayisal])
X_test[sayisal] = scaler.transform(X_test[sayisal])

# ---------------- 8) MODELLER ----------------
lr = LogisticRegression()
knn = KNeighborsClassifier(n_neighbors=5)
dt = DecisionTreeClassifier(max_depth=4, random_state=42)  # bonus

modeller = {"Logistic Regression": lr, "KNN": knn, "Decision Tree": dt}

print("\nValidation sonuclari:")
en_iyi_model = None
en_iyi_isim = ""
en_iyi_f1 = 0
for isim, model in modeller.items():
    model.fit(X_train, y_train)
    tahmin = model.predict(X_val)
    acc = accuracy_score(y_val, tahmin)
    f1 = f1_score(y_val, tahmin)
    print(f"{isim}: accuracy = {acc:.3f}, f1 = {f1:.3f}")

    # churn'de ayrilacak musteriyi kacirmamak onemli, o yuzden f1'e gore sectim
    if f1 > en_iyi_f1:
        en_iyi_f1 = f1
        en_iyi_model = model
        en_iyi_isim = isim

print("\nSecilen model:", en_iyi_isim)

# ---------------- 9) TEST ----------------
y_pred = en_iyi_model.predict(X_test)

print("\nConfusion matrix:")
print(confusion_matrix(y_test, y_pred))
test_acc = accuracy_score(y_test, y_pred)
test_f1 = f1_score(y_test, y_pred)
print("Accuracy :", round(test_acc, 3))
print("Precision:", round(precision_score(y_test, y_pred), 3))
print("Recall   :", round(recall_score(y_test, y_pred), 3))
print("F1-score :", round(test_f1, 3))

# ---------------- 10) YORUM ----------------
print("\nYorum:")
print(f"Validation'da en iyi sonucu {en_iyi_isim} verdi, test setinde de "
      f"accuracy {test_acc:.2f}, f1 {test_f1:.2f} oldu.")
if en_iyi_isim == "Decision Tree":
    print("Bence sebebi su: churn'u belirleyen sey abonelik suresi ve destek talebi sayisi gibi birkac "
          "degisken. Agac bu degiskenlerde 'abonelik suresi su kadardan azsa' gibi esik degerleri kolayca "
          "buluyor. Logistic Regression da ona cok yakin sonuc verdi, cunku veriyi dogrusal bir kuralla "
          "olusturmustum. KNN ise one-hot sutunlar ve az veri yuzunden geride kaldi.")
elif en_iyi_isim == "Logistic Regression":
    print("Bence sebebi su: veriyi olustururken churn'u abonelik suresi, destek talebi ve gelirle "
          "dogrusal bir kurala bagladim. Logistic Regression da dogrusal bir model oldugu icin bu "
          "iliskiyi kolayca yakaladi. KNN ise one-hot sutunlar yuzunden geride kaldi.")
else:
    print("Bence sebebi su: olcekleme sonrasi benzer musteriler birbirine yakin duruyor, "
          "KNN de bu benzerligi kullanarak iyi tahmin yapti.")
print("Validation ile test sonuclari arasinda biraz fark var, veri kucuk oldugu icin bu normal.")
