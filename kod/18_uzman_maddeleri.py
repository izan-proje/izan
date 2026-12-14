"""
18_uzman_maddeleri.py  -  UZMAN DEGERLENDIRMESI ICIN KOR KARSILASTIRMA MADDELERI
=================================================================================
Deney 2'de gerekce kalitesini otomatik olcutlerle olctuk. Bunu GERCEK UZMANLARLA
dogrulamak icin "kor karsilastirma" yapilir: uzman ayni iddia icin iki gerekce
gorur (biri Izan'in, biri standart XAI'nin); hangisinin hangisi oldugunu bilmez.
Sira her iddia icin rastgele belirlenir. Anahtar (hangi gerekce kimin) ayri bir
dosyada saklanir ve analizde kullanilir. Iddialar test setinden, siyasi olmayan
konulardan ve iki yontemin farkli cumle sectigi orneklerden secilir.
"""
import sys, os, json, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, joblib
from ortak import cumlelere_bol, tr_kucuk
from izan_cekirdek import Izan
random.seed(2027)
C = f"{KOK}/cikti"; iz = Izan(C); k = joblib.load(f"{C}/karar_modeli.joblib"); km, kv = k["model"], k["vek"]
t = pd.read_csv(f"{KOK}/veri/test.csv")
yasak = r"parti|chp|akp|mhp|hdp|erdoğan|kılıçdaroğlu|imamoğlu|seçim|altılı|bakan|suriyeli|mülteci|israil|filistin|kürt|cumhurbaşkan|fetö|pkk|din|gülen|trump|ukrayna|rusya|afgan|twitter hesabı|instagram sayfası|instagram hesabı|facebook sayfası|paylaşımda|cinsel|tecavüz|soylu|papa|imam|serhendi|pakistan|bakanı|vali|kehanet|ırk|etnik|göçmen"
konu = r"deprem|afet|aşı|kanser|virüs|covid|yangın|sel |tsunami|ilaç|hastane|bina|uçak|nasa|bilim|maske"
# Not: Turkce "İ" harfi nedeniyle filtre tr_kucuk ile kucultulmus metne uygulanir
kucuk = t.claim.map(tr_kucuk)
aday = t[(t.claim.str.len() < 120) & (t.kategori == "Yanlış") & ~kucuk.str.contains(yasak) & kucuk.str.contains(konu)]
maddeler, anahtar = [], []
for _, r in aday.sample(frac=1, random_state=7).iterrows():
    cs = cumlelere_bol(r["evidence"])
    if len(cs) < 4: continue
    c = list(km.classes_).index(km.predict(kv.transform([r["claim"] + " " + str(r["evidence"])]))[0])
    std = cs[int(np.argmax(kv.transform(cs) @ km.coef_[c]))]; _, g = iz.gerekce_sec(r["claim"], r["evidence"]); izn = cs[g]
    if std == izn or max(len(std), len(izn)) > 330: continue
    sira = random.random() < 0.5
    no = len(maddeler) + 1
    maddeler.append({"no": no, "iddia": r["claim"], "gerekce_1": izn if sira else std, "gerekce_2": std if sira else izn})
    anahtar.append({"no": no, "izan_hangisi": 1 if sira else 2, "uzman_ozeti": str(r["summary"])[:300]})
    if len(maddeler) == 10: break
json.dump(maddeler, open(f"{C}/uzman_maddeleri.json", "w"), ensure_ascii=False, indent=1)
pd.DataFrame(anahtar).to_csv(f"{C}/uzman_anahtar_GIZLI.csv", index=False)
for m in maddeler: print(m["no"], m["iddia"][:80])
