"""
veri_hazirla.py: Ham veriyi temizler; eğitim, test ve arşiv tablolarını oluşturur

Girdi : fctr.csv (3238 doğrulanmış iddia), bultenler.parquet (resmî bültenler),
        teyit_ek, dogrulukpayi_ek, dogrula_ek (diğer doğrulama yazıları)
Çıktı : egitim.csv, test.csv, fctr_temiz.csv, bulten_test.csv, arsiv.csv
"""
import re
import pandas as pd
from sklearn.model_selection import train_test_split
from araclar import VERI, TOHUM, oku

# Doğrulama kuruluşlarının farklı adlarla verdiği kararlar üç sınıfa indirilir
SINIF = {"yanlış": "Yanlış", "çoğunlukla yanlış": "Yanlış", "doğru": "Doğru", "çoğunlukla doğru": "Doğru"}
AFET = r"deprem|afet|enkaz|sel |sele |yangın|tsunami|afad|artçı|depremzede"      # afet iddialarını bulmak için

# ---------- 1) FCTR verisi ----------
fctr = pd.read_csv(f"{VERI}/fctr.csv", sep="\t").dropna(subset=["claim", "label"])   # iddiası ya da kararı boş olanları at
fctr["claim"] = fctr["claim"].astype(str).str.strip()                    # baştaki ve sondaki boşlukları sil
fctr = fctr[fctr["claim"].str.len() > 5].copy()                          # çok kısa kayıtları at
fctr["kategori"] = fctr["label"].map(SINIF).fillna("Belirsiz/Karışık")   # listede olmayan kararlar "karışık" sayılır
egitim, test = train_test_split(fctr, test_size=0.2, random_state=TOHUM, stratify=fctr["kategori"])   # %80 eğitim, %20 test
fctr.to_csv(f"{VERI}/fctr_temiz.csv", index=False)
egitim.to_csv(f"{VERI}/egitim.csv", index=False)
test.to_csv(f"{VERI}/test.csv", index=False)

# ---------- 2) Resmî bültenler: modelin hiç görmediği ikinci test ----------
bulten = pd.read_parquet(f"{VERI}/bultenler.parquet")
b = bulten[bulten["claim"].str.len().between(40, 800)]                   # bozuk okunmuş kayıtları dışarıda bırak
bulten_test = pd.DataFrame({"claim": b["claim"], "evidence": b["fact_check"], "kategori": "Yanlış",
                            "afet": b["claim"].str.contains(AFET, case=False)})      # bültendeki iddiaların hepsi yanlış
bulten_test.to_csv(f"{VERI}/bulten_test.csv", index=False)

# ---------- 3) Bültenlerin içindeki iddia başlıklarını ayıkla ----------
BASLIK = re.compile(r'[“”"]([^“”"]{10,200})[“”"]\s*(?:İddias|iddias)')   # tırnak içindeki metin + "iddiası"
temizle = lambda s: " ".join(str(s).replace("˿", " ").split())           # PDF'ten kalan bozuk işaretler
satirlar = []
for _, r in bulten.iterrows():
    metin = temizle(r["claim"])
    basliklar = list(BASLIK.finditer(metin))
    buyuk = [x for x in basliklar if "İddias" in x.group(0)]             # asıl başlıklar büyük harfle başlar
    if not basliklar or len(buyuk) > 4:                                  # başlık yoksa ya da içindekiler sayfasıysa geç
        continue
    son = buyuk[-1] if buyuk else basliklar[-1]                          # açıklamaya en yakın başlık
    kanit = re.sub(r"\s*\d{1,4}\s?—\s*", " ", metin[son.start():] + " " + temizle(r["fact_check"]))   # sayfa numaralarını sil
    satirlar.append({"claim": son.group(1).strip() + " iddiası", "evidence": kanit, "etiket": "Yanlış",
                     "tarih": f"Bülten {r['bulletin_number']}", "kaynak": "Resmi bülten"})
bulten_iddia = pd.DataFrame(satirlar).drop_duplicates(subset="claim")    # tekrarları at
bulten_iddia = bulten_iddia[bulten_iddia["evidence"].str.len() > 80]     # açıklaması çok kısa olanları at

# ---------- 4) Arşiv: bütün doğrulanmış iddialar tek tabloda ----------
parcalar = [pd.DataFrame({"claim": fctr["claim"], "evidence": fctr["evidence"].astype(str), "etiket": fctr["kategori"],
                          "tarih": fctr["date"], "kaynak": "FCTR"}), bulten_iddia]
arsiv = pd.concat(parcalar, ignore_index=True)
arsiv["url"] = arsiv["claim"].map(dict(zip(fctr["claim"], fctr["url"]))).fillna("")   # doğrulama yazısının adresi
for dosya, kaynak in [("teyit_ek.csv.gz", "teyit.org"), ("dogrulukpayi_ek.csv", "Doğruluk Payı"), ("dogrula_ek.csv.gz", "Doğrula")]:
    ek = oku(dosya)
    kanit = ek["evidence"].astype(str)
    if "summary" in ek:                                                  # özeti olan yazılarda özet başa eklenir
        kanit = (ek["summary"].fillna("") + " " + kanit).str.strip()
    ek = pd.DataFrame({"claim": ek["claim"], "evidence": kanit, "etiket": ek["kategori"], "tarih": "", "kaynak": kaynak, "url": ek["url"]})
    arsiv = pd.concat([arsiv, ek], ignore_index=True)
arsiv = arsiv.drop_duplicates(subset="claim")                            # aynı iddia iki kez olmasın
arsiv.to_csv(f"{VERI}/arsiv.csv", index=False)

print("Eğitim:", len(egitim), "| test:", len(test), "| bülten:", len(bulten_test), "| arşiv:", len(arsiv))
print(arsiv["kaynak"].value_counts())
