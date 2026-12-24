"""
saglamlik.py: Sonuçlar tesadüf ya da hile olabilir mi?

1) Sızıntı  : eğitimdeki iddialara çok benzeyen bültenler çıkarılınca sonuç değişiyor mu?
2) Ezber    : yazıdaki "asılsız", "doğru değildir" gibi sözler silinince model çalışıyor mu?
3) Tekrar   : veri beş farklı biçimde bölününce sonuçlar aynı yönde mi?
"""
import random
import re
import pandas as pd
from sklearn.model_selection import train_test_split
from araclar import (oku, model_ac, tahmin, basari, yakalama, ek_veri, iddia_ve_kanit, iddia_modeli, kelime_modeli, karar_modeli,
                     cumle_tablosu, secici_egit, secici_puani, platform_testi, model_sozlugu, dil_modeli_ac, anlam_vektorleri,
                     arama_metni, sonuc_kaydet, PLATFORM)

egitim, test, fctr, bulten = oku("egitim.csv"), oku("test.csv"), oku("fctr_temiz.csv"), oku("bulten_test.csv")
karar_tum, sonuc = model_ac("karar_modeli_tum"), {}

# ---------- 1) Sızıntı kontrolü ----------
dil = dil_modeli_ac("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
bulten_v = anlam_vektorleri(dil, bulten["claim"].map(arama_metni))
fctr_v = anlam_vektorleri(dil, fctr["claim"].map(arama_metni))
temiz = (bulten_v @ fctr_v.T).max(axis=1) < 0.80                         # eğitimde benzeri olmayan bültenler
sonuc["sizinti"] = {"cikarilan_kayit": int((~temiz).sum()), "butun_bultenler_%": yakalama(karar_tum, iddia_ve_kanit(bulten)),
                    "benzerler_cikinca_%": yakalama(karar_tum, iddia_ve_kanit(bulten[temiz]))}

# ---------- 2) Ezber kontrolü ----------
HUKUM = re.compile(r"\b(doğru değil\w*|doğruyu yansıtma\w*|gerçeği yansıtma\w*|gerçek dışı\w*|asılsız\w*|yalan\w*|yanlış\w*|"
                   r"manipülasyon\w*|dezenformasyon\w*|uydurma\w*|sahte\w*|çarpıtı\w*|aslı yok\w*|doğrudur|doğru\w*|"
                   r"iddia edildiği gibi değil\w*|bulunmamaktadır|söz konusu değil\w*|değildir)\b", re.IGNORECASE)
sil = lambda metin: HUKUM.sub(" ", metin)                                # sonucu ele veren sözleri siler
model = kelime_modeli(iddia_ve_kanit(egitim).map(sil), egitim["kategori"])
model_tum = kelime_modeli(iddia_ve_kanit(fctr).map(sil), fctr["kategori"])
sonuc["ezber"] = {"test_makro_F1": basari(test["kategori"], tahmin(model, iddia_ve_kanit(test).map(sil)))["makro_F1"],
                  "bulten_yakalama_%": yakalama(model_tum, iddia_ve_kanit(bulten).map(sil))}

# ---------- 3) Beş farklı bölmede baştan tekrar ----------
satirlar = []
for tohum in [1, 2, 3, 4, 5]:
    random.seed(tohum)
    e, s = train_test_split(fctr, test_size=0.2, random_state=tohum, stratify=fctr["kategori"])
    e, s = e.reset_index(drop=True), s.reset_index(drop=True)
    model = iddia_modeli(e["claim"], e["kategori"])                      # Deney 1'in tekrarı
    platform, rastgele = platform_testi(lambda x: tahmin(model, x), s[s["claim"].str.contains(PLATFORM)]["claim"], model_sozlugu(model))
    buyuk = pd.concat([e, ek_veri(s)])
    karar = karar_modeli(iddia_ve_kanit(buyuk), buyuk["kategori"])       # Deney 3'ün tekrarı
    b = basari(s["kategori"], tahmin(karar, iddia_ve_kanit(s)))
    c = cumle_tablosu(s)                                                 # Deney 2'nin tekrarı
    c["puan"] = secici_puani(secici_egit(cumle_tablosu(e)), c)
    satirlar.append({"platform_degisince_%": platform.mean(), "rastgele_degisince_%": rastgele.mean(), "karar_makro_F1": b["makro_F1"],
                     "izan_gerekce_F1": c.loc[c.groupby("yazi")["puan"].idxmax(), "F1"].mean()})
tekrar = pd.DataFrame(satirlar)
sonuc["bes_bolme"] = {k: {"ortalama": round(tekrar[k].mean(), 3), "standart_sapma": round(tekrar[k].std(), 3)} for k in tekrar}

sonuc_kaydet("saglamlik", sonuc)
