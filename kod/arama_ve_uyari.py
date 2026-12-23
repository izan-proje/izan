"""
arama_ve_uyari.py: Arşiv araması, ikna taktikleri ve dolandırıcılık uyarısı ne kadar doğru?

1) Aynı iddia farklı kelimelerle yazılınca İzan onu arşivde bulabiliyor mu?
2) Gerçek gönderilere konan etiketler doğru mu?
3) "Hemen paylaşın" gibi ikna taktikleri yanlış bilgide daha sık mı?
4) Para, kod ve şifre isteyen mesajlar yakalanıyor mu, masum mesajda boşuna uyarı çıkıyor mu?
"""
import json
import re
import subprocess
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from araclar import (oku, arama_metni, gonderi_temizle, kelimeler, benzerlik, dil_modeli_ac, anlam_vektorleri, sonuc_kaydet,
                     cubuk_grafik, ANA)

AGIRLIK, ARAMA_ESIGI = 0.2, 0.80                                         # harf benzerliğinin payı ve eşik (ayrı sorgularda seçildi)
arsiv, fctr, sonuc = oku("arsiv.csv").fillna(""), oku("fctr_temiz.csv"), {}

# ---------- 1) Arşiv araması ----------
E5 = dil_modeli_ac("intfloat/multilingual-e5-base")                      # soru ve cevap eşleştirmek için eğitilmiş hazır model
arsiv_metin = arsiv["claim"].map(arama_metni)
arsiv_v = anlam_vektorleri(E5, "passage: " + arsiv_metin)                # model arşiv kaydını "passage", soruyu "query" diye ister
harf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)    # 3-5 harflik parçalar
arsiv_h = harf.fit_transform(arsiv_metin)

def arama(sorgular):
    """Her sorgunun arşivdeki bütün iddialara benzerliği: (anlam, harf)."""
    s = [arama_metni(x) for x in sorgular]
    return anlam_vektorleri(E5, ["query: " + x for x in s]) @ arsiv_v.T, (harf.transform(s) @ arsiv_h.T).toarray()

sorgular, hedefler = [], []                                              # sorgu: doğrulayıcının özetindeki ilk cümle
for no, r in fctr.iterrows():
    ilk = re.split(r"(?<=[.!?])\s*(?=[A-ZÇĞİÖŞÜ“\"])", str(r["summary"]))[0].strip()
    if len(ilk) >= 25 and benzerlik(kelimeler(ilk), kelimeler(r["claim"])) <= 0.8:           # iddiayı aynen tekrar edenleri alma
        sorgular.append(ilk); hedefler.append(no)
sinav = np.random.default_rng(0).random(len(hedefler)) >= 0.5            # sorguların yarısı ayar, yarısı sınav için
sorgular, hedefler = np.array(sorgular)[sinav], np.array(hedefler)[sinav]
anlam, harfler = arama(sorgular)
minilm = dil_modeli_ac("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
v = anlam_vektorleri(minilm, arsiv_metin)
ayni = (v[hedefler] @ v.T) >= 0.85                                       # aynı iddianın arşivdeki kopyaları da doğru sayılır
sonuc["arsiv_aramasi"] = {"sorgu": len(sorgular)}
for ad, B in [("anlam", anlam), ("harf", harfler), ("İzan (ikisi birlikte)", (1 - AGIRLIK) * anlam + AGIRLIK * harfler)]:
    en_iyi_dogru = np.where(ayni, B, -1).max(axis=1)                     # doğru kaydın aldığı puan
    sira = (B > en_iyi_dogru[:, None]).sum(axis=1)                       # doğru kaydın önünde kaç kayıt var?
    sonuc["arsiv_aramasi"][ad] = {"ilk_sirada_%": round(100 * np.mean(sira == 0), 1), "ilk_beste_%": round(100 * np.mean(sira < 5), 1)}
yanlis_puan = np.where(ayni, -1, B).max(axis=1)                          # iddia arşivde olmasaydı en yüksek puan ne olurdu?
sonuc["arsiv_aramasi"]["yanlis_eslesme_%"] = round(100 * np.mean(yanlis_puan >= ARAMA_ESIGI), 1)

# ---------- 2) Gerçek gönderilerde etiket isabeti ----------
g, olaylar = oku("mide22_tr.csv.gz"), oku("mide22_tr_olaylar.csv")       # 40 olayla ilgili 5064 gönderi
numara = lambda x: int(re.sub(r"\D", "", str(x)))                        # "EV12" -> 12
son = lambda adres: re.sub(r"^analiz-", "", str(adres).rstrip("/").split("/")[-1])           # adresin son bölümü
olay_adresi = {numara(o.EventNo): son(o.Link) for o in olaylar.itertuples()}                 # olayın doğrulama yazısı
olay_v = dict(zip(map(numara, olaylar["EventNo"]), anlam_vektorleri(E5, ["passage: " + arama_metni(x) for x in olaylar["Event"]])))
arsiv_adresi, olay = arsiv["url"].map(son).values, g["event_id"].map(numara).values
a, h = arama(g["metin"].map(gonderi_temizle))
arsivde = np.isin(olay, [o for o, adres in olay_adresi.items() if adres in set(arsiv_adresi)])
ilgili = g["label"].isin(["True", "False"]).values & arsivde             # olayla gerçekten ilgili gönderiler
ayar, olcum = olay % 2 == 1, olay % 2 == 0                               # tek numaralı olaylarda eşik seç, çiftlerde ölç
for ad, B, adaylar in [("sunucuyla", (1 - AGIRLIK) * a + AGIRLIK * h, np.arange(0.70, 0.931, 0.005)), ("kurulumsuz", h, np.arange(0.20, 0.95, 0.01))]:
    en, puan = B.argmax(axis=1), B.max(axis=1)                           # her gönderinin en çok benzediği iddia
    dogru = np.array([arsiv_adresi[j] == olay_adresi[o] or olay_v[o] @ arsiv_v[j] >= 0.92 for j, o in zip(en, olay)])
    isabet = lambda secim, esik: dogru[secim & ilgili & (puan >= esik)].mean() if (secim & ilgili & (puan >= esik)).any() else 0
    esik = min(e for e in adaylar.round(3) if isabet(ayar, e) >= 0.90)   # isabeti en az %90 olan en düşük eşik
    sonuc["gonderi_etiketleri_" + ad] = {"esik": esik, "isabet_%": round(100 * isabet(olcum, esik), 1),
                                         "etiketlenen_%": round(100 * np.mean((puan >= esik)[olcum & ilgili]), 1)}

# ---------- 3 ve 4) Kuralların ölçümü: eklentinin kullandığı JavaScript dosyaları çalıştırılır ----------
def javascript(dosya, islem, metinler):
    """eklenti/ klasöründeki kural dosyasını metinlere uygular; uyarı çıkanlar True olur."""
    kod = (f"const K=require(process.argv[1]);let g='';process.stdin.on('data',d=>g+=d).on('end',"
           f"()=>console.log(JSON.stringify(JSON.parse(g).map(m=>{islem}))))")
    cevap = subprocess.run(["node", "-e", kod, f"{ANA}/eklenti/{dosya}"], input=json.dumps([str(m) for m in metinler]),
                           capture_output=True, text=True, check=True)
    return np.array(json.loads(cevap.stdout))

yuzde = lambda x: round(100 * np.mean(x), 1)
haber = oku("yaygin_tfnd.csv.gz")                                        # Türkçe haberler: sahte ve gerçek
taktik_h, taktik_g = [javascript("eslestir.js", "K.taktikler(m).length>0", x) for x in (haber["metin"], g["metin"])]
sonuc["taktik_gorulen_%"] = {"sahte_haber": yuzde(taktik_h[haber["etiket"] == "Sahte"]), "gercek_haber": yuzde(taktik_h[haber["etiket"] == "Gerçek"]),
                             "yanlis_gonderi": yuzde(taktik_g[g["label"] == "False"]), "dogru_gonderi": yuzde(taktik_g[g["label"] == "True"])}

sms = pd.read_csv(f"{ANA}/veri/turkce_sms.csv.gz", sep=";").dropna(subset=["Message"]).drop_duplicates("Message")
sms = sms.sample(frac=1, random_state=42).iloc[len(sms) // 2:]           # kurallar ilk yarıya bakılarak yazıldı, ikinci yarı sınavdır
uyari, kisisel = javascript("tuzak.js", "K.bul(m)!==null", sms["Message"]), (sms["GroupText"] == "Normal").values
ornek = pd.read_csv(f"{ANA}/veri/tuzak_senaryo.csv", sep=";").iloc[1::2] # bu proje için yazılmış örnek mesajların sınav yarısı
uyari_o, tuzak = javascript("tuzak.js", "K.bul(m)!==null", ornek["metin"]), (ornek["tur"] != "yok").values
# Not: Örnek mesajlarda ilk ölçüm 22/24 idi. Kaçan bir mesaj güvenlik açığı olduğu için kurala sonradan eklendi;
# bu yüzden raporda ilk ölçüm yazar, aşağıdaki sayı ise bir fazla çıkar.
sonuc["dolandiricilik_uyarisi"] = {"kisisel_mesaj": int(kisisel.sum()), "bosuna_uyari": int(uyari[kisisel].sum()),
                                   "reklam_mesaji": int((~kisisel).sum()), "reklamda_uyari": int(uyari[~kisisel].sum()),
                                   "ornek_tuzak": int(tuzak.sum()), "yakalanan": int(uyari_o[tuzak].sum())}

sonuc_kaydet("arama_ve_uyari", sonuc)
cubuk_grafik("taktik", "Metinlerde ikna taktiği görülme oranı", {k.replace("_", "\n"): v for k, v in sonuc["taktik_gorulen_%"].items()})
