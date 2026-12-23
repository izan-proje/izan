"""
deney1_kisayol.py: Deney 1, model doğru nedene mi bakıyor?

İddiadaki "Twitter" kelimesi "Instagram" olunca iddianın doğruluğu değişmez.
Model kararını değiştiriyorsa içeriğe değil, platform adına bakıyordur.
İkinci bölümde yaygın kullanılan veri setleriyle eğitilen modeller gerçek iddialarda sınanır.
"""
import random
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import GroupKFold, train_test_split
from araclar import (oku, model_ac, tahmin, basari, yakalama, iddia_modeli, lojistik, platform_testi, model_sozlugu, guven_araligi,
                     sonuc_kaydet, cubuk_grafik, PLATFORM, PLATFORMLAR, TOHUM)

egitim, test, bulten = oku("egitim.csv"), oku("test.csv"), oku("bulten_test.csv")
platformlu = test[test["claim"].str.contains(PLATFORM)]                  # içinde platform adı geçen 175 iddia
sonuc = {"platform_gecen_iddia": len(platformlu)}

# ---------- 1) Kısayol testi ve kısayolu kapatmanın iki yolu ----------
maskele = lambda s: PLATFORM.sub("PLATFORM", str(s))                     # 1. yol: platform adlarını gizle
cogaltilmis = [egitim]                                                   # 2. yol: her iddiayı yedi platformla da öğret
for p in PLATFORMLAR:
    kopya = egitim[egitim["claim"].str.contains(PLATFORM)].copy()
    kopya["claim"] = kopya["claim"].map(lambda s: PLATFORM.sub(p, s))
    cogaltilmis.append(kopya)
cogaltilmis = pd.concat(cogaltilmis).drop_duplicates(subset=["claim"])
aynen = lambda s: s                                                      # metni değiştirmeyen işlem
denemeler = {"ilk_model": (model_ac("iddia_modeli"), aynen),
             "platform_gizlenince": (iddia_modeli(egitim["claim"].map(maskele), egitim["kategori"]), maskele),
             "veri_cogaltilinca": (iddia_modeli(cogaltilmis["claim"], cogaltilmis["kategori"]), aynen)}
random.seed(TOHUM)
for ad, (model, islem) in denemeler.items():
    platform, rastgele = platform_testi(lambda x: tahmin(model, [islem(m) for m in x]), platformlu["claim"], model_sozlugu(model))
    sonuc[ad] = {"platform_degisince_%": round(platform.mean(), 1), "guven_araligi": guven_araligi(platform),
                 "rastgele_kelime_degisince_%": round(rastgele.mean(), 1),
                 "test": basari(test["kategori"], tahmin(model, test["claim"].map(islem))),
                 "bulten_yakalama_%": yakalama(model, bulten["claim"].map(islem))}

# ---------- 2) Yaygın veri setleriyle eğitilen modeller ----------
def uslup(metinler):
    """Kelimelere hiç bakmadan yalnızca yazı biçimini ölçer: uzunluk, noktalama, büyük harf, rakam, ünlem..."""
    satirlar = []
    for m in metinler:
        n, k = max(len(m), 1), m.split()
        satirlar.append([np.log1p(len(m)), np.log1p(len(k)), np.mean([len(x) for x in k]) if k else 0,
                         sum(h in ".,;:!?\"'’“”()" for h in m) / n, sum(h.isupper() for h in m) / n,
                         sum(h.isdigit() for h in m) / n, m.count("!") / n, m.count("?") / n, m.count("\n") / n])
    return np.array(satirlar)

fctr = oku("fctr_temiz.csv")
fctr = fctr[fctr["kategori"] != "Belirsiz/Karışık"]                      # bu veri setlerinde yalnızca iki sınıf var
for ad, dosya in [("zaytung_hurriyet", "yaygin_tfnd.csv.gz"), ("kaggle", "yaygin_kaggle.csv.gz")]:
    d = oku(dosya).dropna()
    y = np.where(d["etiket"] == "Sahte", "Yanlış", "Doğru")              # etiketleri FCTR ile aynı ada çevir
    X_egitim, X_test, y_egitim, y_test = train_test_split(d["metin"], y, test_size=0.2, stratify=y, random_state=TOHUM)
    model = iddia_modeli(X_egitim, y_egitim)
    uslup_modeli = lojistik(1.0).fit(uslup(X_egitim), y_egitim)          # yalnızca yazı biçimine bakan model
    sonuc[ad] = {"kendi_verisinde_dogruluk_%": round(100 * accuracy_score(y_test, tahmin(model, X_test)), 1),
                 "yalnizca_uslupla_%": round(100 * accuracy_score(y_test, uslup_modeli.predict(uslup(X_test))), 1),
                 "gercek_iddialarda_%": round(100 * balanced_accuracy_score(fctr["kategori"], tahmin(model, fctr["claim"])), 1)}

# ---------- 3) Gerçek gönderiler: model yeni bir olayda da başarılı mı? ----------
g = oku("mide22_tr.csv.gz")
g = g[g["label"].isin(["False", "True"])].reset_index(drop=True)
y = np.where(g["label"] == "False", "Yanlış", "Doğru")
X_egitim, X_test, y_egitim, y_test = train_test_split(g["metin"], y, test_size=0.2, stratify=y, random_state=TOHUM)
karisik = balanced_accuracy_score(y_test, tahmin(iddia_modeli(X_egitim, y_egitim), X_test))      # olaylar karışık bölünürse
yeni_olay = []
for e, t in GroupKFold(5).split(g, y, g["event_id"]):                    # test edilen olay eğitimde hiç yok
    yeni_olay.append(balanced_accuracy_score(y[t], tahmin(iddia_modeli(g["metin"][e], y[e]), g["metin"][t])))
sonuc["gercek_gonderiler"] = {"rastgele_bolme_%": round(100 * karisik, 1), "hic_gormedigi_olay_%": round(100 * np.mean(yeni_olay), 1)}

sonuc_kaydet("deney1", sonuc)
cubuk_grafik("deney1_kisayol", "Modelin kararı ne sıklıkla değişiyor?",
             {"Rastgele kelime değişince": sonuc["ilk_model"]["rastgele_kelime_degisince_%"],
              "Platform adı değişince": sonuc["ilk_model"]["platform_degisince_%"]})
