"""
07_zaman_ve_afet.py  —  DENEY 3: HİÇ GÖRÜLMEMİŞ VERİ, ZAMAN VE AFET
===================================================================

AMAÇ (bu dosya ne işe yarar?)
  Modelleri (1) eskiden yeniye zaman ayrımıyla, (2) hiç görmedikleri resmî
  dezenformasyon bültenlerinde, (3) deprem ve afet iddialarında sınar.

BASİTÇE ANLATIRSAK
  Sadece ders kitabındaki sorularla değil, başka bir yayınevinin sorularıyla
  da sınamak gibi. Model gerçekten öğrendiyse yeni kaynakta da başarılı
  olmalı.

NE GİRER? (girdi)
  - veri/fctr.csv
  - veri/egitim.csv
  - veri/test.csv
  - İnternet: resmî bültenler (Hugging Face, iletisim/dezenformasyon-bultenleri)

NE ÇIKAR? (çıktı)
  - cikti/deney3_sonuc.json

NASIL ÇALIŞTIRILIR?
  python kod/07_zaman_ve_afet.py   (Colab defteri, adım 7)

AYRINTILAR
  3a) ZAMAN KAYMASI: Egitim/test ayrimini rastgele degil, zamana gore yapariz:
      eski yillardaki iddialarla egitip son donemin iddialarinda test ederiz.
      Gercek hayatta model hep "gecmisten ogrenip gelecegi" degerlendirir.
  3b) DIS TEST: Hic gormedigi, farkli bir kaynaktan gelen guncel resmi
      dezenformasyon bultenlerindeki (tamami "yanlis" olarak dogrulanmis)
      iddialarda model kacini "yanlis" olarak isaretliyor?
  3c) AFET ALT ANALIZI: Deprem/afet iddialarinda basari diger iddialardan farkli mi?
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import tr_kucuk, cumlelere_bol, kelimeler, f1
import re, json
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from huggingface_hub import hf_hub_download

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # proje ana klasoru (kod/ klasorunun bir ustu)
AFET = r"deprem|afet|enkaz|sel |sele |yangın|tsunami|afad|artçı|depremzede"

# ---------------- 0) Veriyi oku; tarih ve afet bilgisini ekle ----------------
df = pd.read_csv(f"{KOK}/veri/fctr.csv", sep="\t")
harita = {"yanlış": "Yanlış", "çoğunlukla yanlış": "Yanlış", "doğru": "Doğru", "çoğunlukla doğru": "Doğru"}
df["kategori"] = df["label"].map(harita).fillna("Belirsiz/Karışık")
df["tarih"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
df["yil"] = df["tarih"].dt.year
df["afet"] = df["claim"].str.contains(AFET, case=False) | df["summary"].astype(str).str.contains(AFET, case=False)
print("Yillara gore iddia sayisi:\n", df["yil"].value_counts().sort_index().to_string())

# Aynı ayarlarla TF-IDF + lojistik regresyon modeli kuran yardımcı.
def kur(egitim_metin, egitim_y):
    v = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2, sublinear_tf=True, preprocessor=tr_kucuk)
    m = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
    m.fit(v.fit_transform(egitim_metin), egitim_y)
    return v, m

sonuc = {}

# 3a) Eski iddialarla eğit, yeni iddialarla sına: model zamanla eskiyor mu?
# ---------- 3a: zaman kaymasi ----------
kesim = pd.Timestamp("2022-07-01")
eski, yeni = df[df["tarih"] < kesim], df[df["tarih"] >= kesim]
from sklearn.model_selection import train_test_split
for ad, metin in [("sadece_iddia", lambda d: d["claim"]), ("iddia_kanit", lambda d: d["claim"] + " " + d["evidence"].astype(str))]:
    # rastgele ayrim (ayni test buyuklugu) ile zamana gore ayrimi karsilastir
    tr_, te_ = train_test_split(df, test_size=len(yeni) / len(df), random_state=42, stratify=df["kategori"])
    v, m = kur(metin(tr_), tr_["kategori"]); f_rast = f1_score(te_["kategori"], m.predict(v.transform(metin(te_))), average="macro")
    v, m = kur(metin(eski), eski["kategori"]); f_zaman = f1_score(yeni["kategori"], m.predict(v.transform(metin(yeni))), average="macro")
    sonuc[f"zaman_{ad}"] = {"rastgele_ayrim_macroF1": round(f_rast, 3), "zamana_gore_macroF1": round(f_zaman, 3),
                            "egitim_n": len(eski), "test_n": len(yeni)}
    print(f"\n3a [{ad}] rastgele ayrim Macro F1={f_rast:.3f} | eski->yeni Macro F1={f_zaman:.3f}  (egitim {len(eski)}, test {len(yeni)})")

# 3b) FCTR ile eğit, hiç görülmemiş resmî bültenlerde sına (dış test).
# ---------- 3b: resmi bultenler dis test ----------
p = hf_hub_download("iletisim/dezenformasyon-bultenleri", "data/train-00000-of-00001.parquet", repo_type="dataset")
dmm = pd.read_parquet(p)
dmm = dmm[dmm["claim"].str.len().between(40, 800)].copy()   # cok bozuk/birlesmis kayitlari disarida birak
dmm["afet"] = dmm["claim"].str.contains(AFET, case=False)
for ad, metin_f, metin_d in [("sadece_iddia", lambda d: d["claim"], lambda d: d["claim"]),
                             ("iddia_kanit", lambda d: d["claim"] + " " + d["evidence"].astype(str), lambda d: d["claim"] + " " + d["fact_check"])]:
    v, m = kur(metin_f(df), df["kategori"])
    t = m.predict(v.transform(metin_d(dmm)))
    oran = float(np.mean(t == "Yanlış")); oran_afet = float(np.mean(t[dmm["afet"].values] == "Yanlış"))
    sonuc[f"dis_test_{ad}"] = {"n": len(dmm), "yanlis_isaretleme_orani": round(100 * oran, 1),
                               "afet_n": int(dmm["afet"].sum()), "afet_yanlis_isaretleme_orani": round(100 * oran_afet, 1)}
    print(f"\n3b [{ad}] resmi bultenlerde 'Yanlis' isaretleme: %{100*oran:.1f} (n={len(dmm)}) | afet iddialarinda %{100*oran_afet:.1f} (n={int(dmm['afet'].sum())})")

# 3c) Test setindeki deprem/afet iddialarında başarı.
# ---------- 3c: afet alt analizi (FCTR test seti, iddia+kanit) ----------
test = pd.read_csv(f"{KOK}/veri/test.csv"); egitim = pd.read_csv(f"{KOK}/veri/egitim.csv")
test["afet"] = test["claim"].str.contains(AFET, case=False) | test["summary"].astype(str).str.contains(AFET, case=False)
v, m = kur(egitim["claim"] + " " + egitim["evidence"].astype(str), egitim["kategori"])
t = m.predict(v.transform(test["claim"] + " " + test["evidence"].astype(str)))
for grup, maske in [("afet", test["afet"].values), ("diger", ~test["afet"].values)]:
    y = test["kategori"].values[maske]
    sonuc[f"afet_analizi_{grup}"] = {"n": int(maske.sum()), "macroF1": round(f1_score(y, t[maske], average="macro"), 3),
                                    "yanlis_recall": round(recall_score(y, t[maske], labels=["Yanlış"], average="macro"), 3)}
    print(f"3c [{grup}] n={maske.sum()} Macro F1={sonuc[f'afet_analizi_{grup}']['macroF1']} Yanlis duyarliligi={sonuc[f'afet_analizi_{grup}']['yanlis_recall']}")
print("\nAfet iddialarinin sinif dagilimi (tum FCTR):", df[df["afet"]]["kategori"].value_counts().to_dict())
json.dump(sonuc, open(f"{KOK}/cikti/deney3_sonuc.json", "w"), ensure_ascii=False, indent=2)
