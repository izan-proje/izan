"""
17_once_gerekce_sonra_karar.py  —  ÖNCE GEREKÇE, SONRA KARAR
============================================================

AMAÇ (bu dosya ne işe yarar?)
  Kararı yalnızca iddia ve gerekçe cümlesine bakarak veren ikinci bir model
  kurar; tam kanıtı okuyan modelle karşılaştırır. Bu ikinci model tutarlılık
  denetiminde kullanılır.

BASİTÇE ANLATIRSAK
  Öğrenciden önce kanıtını göstermesini, sonra cevabını yalnızca o kanıta
  dayanarak vermesini istemek gibi. Böylece cevap ile gerekçe birbirine
  bağlı olur.

NE GİRER? (girdi)
  - veri/egitim.csv
  - veri/test.csv
  - cikti/karar_modeli.joblib
  - cikti/model.joblib

NE ÇIKAR? (çıktı)
  - cikti/once_gerekce_sonuc.json
  - cikti/gerekceli_karar_modeli.joblib

NASIL ÇALIŞTIRILIR?
  python kod/17_once_gerekce_sonra_karar.py   (Colab defteri, adım 9b)

AYRINTILAR
  16. dosyadaki S3 testi bir ayrim gosterdi:
    - Standart XAI'nin sectigi cumle modele SADIK (cikarinca karar zayifliyor)
      ama uzman gerekcesine benzemiyor.
    - Izan'in sectigi cumle uzman gerekcesine benziyor ama karar modeli o cumleye
      dayanmiyor (cikarinca karar neredeyse degismiyor).
  COZUM - "once gerekce, sonra karar": Izan once gerekce cumlesini secer, sonra
  KARARI YALNIZCA iddia + bu gerekce cumlesine bakarak verir. Boylece karar,
  tasarim geregi gosterilen gerekceye dayanir (sadakat), gerekce de uzmanlardan
  ogrenilmistir (uzman uyumu). Soru: Bu kisitlama basarida ne kadar kayba yol acar?
  Ayrica: %94'luk dis test sonucu, modelin her seye "yanlis" deme egiliminden mi
  geliyor? Bunu anlamak icin DOGRU iddialari yanlislikla "yanlis" isaretleme
  oranina (yanlis alarm) bakariz.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from ortak import tr_kucuk, cumlelere_bol
from izan_cekirdek import Izan

C = f"{KOK}/cikti"; iz = Izan(C)
egitim = pd.read_csv(f"{KOK}/veri/egitim.csv"); test = pd.read_csv(f"{KOK}/veri/test.csv")

# Her kayıt için girdi = iddia + İzan'ın seçtiği tek gerekçe cümlesi (kanıtın geri kalanı yok).
def gerekceli(df):
    out = []
    for _, r in df.iterrows():
        cs, g = iz.gerekce_sec(r["claim"], r["evidence"])
        out.append(r["claim"] + " " + (cs[g] if g is not None else ""))
    return out
# Not: gerekce secici egitim setinde egitildigi icin egitim gerekceleri biraz iyimser olabilir;
# test gerekceleri secicinin hic gormedigi metinlerden secilir.
Xe, Xt = gerekceli(egitim), gerekceli(test)

# Yalnızca bu kısa girdiyle karar veren modeli eğit.
v = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2, sublinear_tf=True, preprocessor=tr_kucuk)
m = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42).fit(v.fit_transform(Xe), egitim["kategori"])
t_g = m.predict(v.transform(Xt))

# Karşılaştırma: tam kanıtı okuyan İzan modeli ve yalnızca iddiayı okuyan kara kutu.
k = joblib.load(f"{C}/karar_modeli.joblib"); t_tam = k["model"].predict(k["vek"].transform(test["claim"] + " " + test["evidence"].astype(str)))
m0, v0 = joblib.load(f"{C}/model.joblib"), joblib.load(f"{C}/vektorlestirici.joblib"); t_kk = m0.predict(v0.transform(test["claim"]))

# Her model için başarı ve yanlış alarm oranını hesapla, kaydet.
dogru = test["kategori"].values == "Doğru"
sonuc = {}
for ad, t in [("kara_kutu_sadece_iddia", t_kk), ("izan_tum_kanit", t_tam), ("izan_once_gerekce_sonra_karar", t_g)]:
    sonuc[ad] = {"macroF1": round(f1_score(test["kategori"], t, average="macro"), 3),
                 "yanlis_alarm_dogru_iddialarda": round(100 * float(np.mean(t[dogru] == "Yanlış")), 1),
                 "tahmin_edilen_yanlis_orani_tum_test": round(100 * float(np.mean(t == "Yanlış")), 1)}
sonuc["test_dogru_iddia_sayisi"] = int(dogru.sum())
print(json.dumps(sonuc, ensure_ascii=False, indent=1))
json.dump(sonuc, open(f"{C}/once_gerekce_sonuc.json", "w"), ensure_ascii=False, indent=2)
joblib.dump({"model": m, "vek": v}, f"{C}/gerekceli_karar_modeli.joblib")
