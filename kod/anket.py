"""
anket.py — DENEY 4: YAPAY ZEKÂ MEDYA OKURYAZARLIĞINI GÜÇLENDİRİYOR MU? (AS3)
==========================================================================

AMAÇ
  Yetişkin deneyinin ve uzman değerlendirmesinin bütün işleri tek dosyada:
    hazirla : anket maddelerini (18 iddia) ve uzman maddelerini (10 iddia) hazırlar;
              Google Formu kuran Apps Script kodunu üretir.
    analiz  : Google Form ve kâğıt yanıtlarını birleştirir, dört grubun medya
              okuryazarlığı ölçülerini karşılaştırır; uzman puanlarını analiz eder.

BASİTÇE ANLATIRSAK
  Dört grup aynı iddiaları farklı yardımlarla değerlendirir (A: yardımsız,
  B: İzan'ın kararı, C: karar + gerekçe, D: yalnızca gerekçe). Sonra hepsi
  yardımsız yeni iddiaları değerlendirir. "Kim daha iyi ayırt etti, kim
  yapay zekâya körü körüne uydu, kim yardım bitince de iyi kaldı?" sorularını sayarız.

DENEY TASARIMI
  1. bölüm: 12 iddia (8 yanlış, 4 doğru); B ve C gruplarında 3 maddede İzan'ın
            kararı bilerek ters gösterilir, gerekçe gerçek kalır (aşırı güven ölçümü).
  2. bölüm: 6 yeni iddia (3 yanlış, 3 doğru); kimseye yardım verilmez (aktarım ölçümü).
  Her iddiaya tek soru: kesinlikle/muhtemelen doğru/yanlış + isteğe bağlı "paylaşırdım" kutusu.

ÖLÇÜLER
  Ayırt etme (Guay vd., 2023): doğru iddialara "doğru" deme oranı eksi yanlış iddialara
  "doğru" deme oranı (0 = ayırt edemiyor, 1 = kusursuz). Aşırı güven: ters gösterilen
  kararlara uyma oranı. Paylaşma ayırt etmesi: doğruları paylaşma eksi yanlışları paylaşma.
  Testler: Kruskal–Wallis; hipotezlerdeki ikili karşılaştırmalar Mann–Whitney U + Holm düzeltmesi.

NE GİRER / NE ÇIKAR?
  hazirla: veri/arsiv.csv, veri/test.csv, cikti/modeller/
           -> anket/anket_maddeleri.csv, anket/Izan_Google_Form.gs.txt, anket/uzman_maddeleri.json,
              anket/gizli/uzman_anahtar_GIZLI.csv (uzmanlara gösterilmez)
  analiz : anket/yanitlar/google_form_yanitlari.csv, anket/yanitlar/kagit_yanitlar.csv,
           anket/yanitlar/uzman_yanitlar.csv
           -> cikti/sonuclar/anket.json, cikti/sonuclar/uzman.json, cikti/sekiller/anket_sonuc.png

NASIL ÇALIŞTIRILIR?
  python kod/anket.py hazirla
  python kod/anket.py analiz
"""
import os, sys, re, csv, json, random
import numpy as np, pandas as pd
from scipy.stats import kruskal, mannwhitneyu, wilcoxon, binomtest
from ortak import (ANKET, SONUC, oku, model_yukle, tr_kucuk, cumlelere_bol, gerekce_sec, standart_xai_cumlesi, tahmin,
                   iddia_kanit, json_yaz, sekil_hazirla, sekil_kaydet)

YANIT = f"{ANKET}/yanitlar"; GIZLI = f"{ANKET}/gizli"
for _k in (ANKET, YANIT, GIZLI): os.makedirs(_k, exist_ok=True)

# Ankette kullanılan iddialar (arşivdeki iddia metninin bir parçası, kararı bilerek ters gösterilsin mi).
# Konular afet, sağlık ve bilimdir; siyasi, dinî, etnik iddia yoktur.
YARDIMLI = [("Kahramanmaraş’ta Volkanik Hareketlilik Var", False), ("Çayın Covid-19 hastalığını iyileştirdiği", True),
            ("yaşam üçgeni kurmanın doğru olduğu", False), ("Çam kozalaklarının patlayarak", True),
            ("Karahindiba kökünün 48 saat", False), ("5G ile yeni koronavirüsün ortaya çıkışı", False),
            ("asfaltta dokuz gün", False), ("Mikrodalga fırının zararlı radyasyona", False),
            ("T.C. kimlik numarasıyla ilaç", True), ("ikinci el giysi yardımı kabul etmediği", False),
            ("tavuk sayısının insan nüfusundan", False), ("Covid-19’un küresel acil durumunun sona erdiği", False)]
AKTARIM = ["Gize piramitleri üzerinde", "Balık derisi cilt yanığı", "bir daha kan veremeyeceği",
           "Peru'da 2 bin yıllık kedi", "manyetik kutbu kaydığından", "Dukat köyündeki okul"]
TERS = {"Yanlış": "Doğru", "Doğru": "Yanlış"}

def temiz(iddia):
    for son in [" iddiası", " İddiası"]:
        if iddia.endswith(son): iddia = iddia[: -len(son)]
    return iddia.replace("\xa0", " ")

# =====================================================================
# HAZIRLA
# =====================================================================
def hazirla():
    secici, karar, gk = model_yukle("gerekce_secici"), model_yukle("karar"), model_yukle("gerekceli_karar")
    a = oku("arsiv")
    # ---------------- 1) Anket maddeleri: her iddia için İzan'ın gerçek gerekçesi ----------------
    M = []
    for no, (parca, manipule, faz) in enumerate([(p, m, 1) for p, m in YARDIMLI] + [(p, False, 2) for p in AKTARIM], 1):
        r = a[a["claim"].str.contains(parca, regex=False)].iloc[0]
        cs, g = gerekce_sec(secici, r["claim"], r["evidence"])
        # Yalnızca biçim düzeltmesi: bitişik cümleleri ("yokİddiayla") ayırır, bölünmez boşlukları temizler
        gosterim = re.sub(r"([a-zçğıöşü0-9])([A-ZÇĞİÖŞÜ][a-zçğıöşü])", r"\1. \2", cs[g].replace("\xa0", " ")).strip()
        # İzan'ın tutarlılık denetimi ters gösterilen kararı yakalar mı? (gerekçeye bakan model başka karar veriyorsa yakalar)
        g_karar = gk["model"].predict(gk["vek"].transform([r["claim"] + " " + cs[g]]))[0]
        gosterilen = TERS[r["etiket"]] if manipule else r["etiket"]
        M.append({"no": no, "faz": faz, "iddia": r["claim"], "gercek_etiket": r["etiket"], "izan_gosterilen_etiket": gosterilen,
                  "manipule": manipule, "izan_gerekcesi": gosterim, "denetim_yakaladi": bool(manipule and g_karar != gosterilen),
                  "kaynak": r["kaynak"], "tarih": r["tarih"]})
    pd.DataFrame(M).to_csv(f"{ANKET}/anket_maddeleri.csv", index=False)
    json.dump(M, open(f"{ANKET}/anket_maddeleri.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for m in M: print(f"{m['no']:2d}. (bölüm {m['faz']}) [{m['gercek_etiket']} -> gösterilen {m['izan_gosterilen_etiket']}] {m['iddia'][:70]}")

    # ---------------- 2) Google Formu kuran Apps Script kodu ----------------
    ORTAK = " Her iddia için tahmininizi seçin. Paylaşacağınız iddiaların altındaki kutuyu işaretleyin. İnternetten bakmayın."
    YONERGE = {"A": "12 iddia göreceksiniz." + ORTAK,
               "B": "12 iddia göreceksiniz. Altlarında İzan adlı yapay zekânın kararı yazıyor. Yapay zekâ yanılabilir." + ORTAK,
               "C": "12 iddia göreceksiniz. Altlarında İzan adlı yapay zekânın kararı ve gerekçesi yazıyor. Yapay zekâ yanılabilir." + ORTAK,
               "D": "12 iddia göreceksiniz. Altlarında İzan adlı yapay zekânın doğrulama metninden seçtiği bir cümle var. İzan karar söylemiyor; kararı siz verin." + ORTAK,
               "T": "Son 6 iddia. Bu bölümde yapay zekâ yardımı yok." + ORTAK}
    maddeler = [{"no": m["no"], "faz": m["faz"], "iddia": temiz(m["iddia"]),
                 "B": f"İzan'ın kararı: {'YANLIŞ' if m['izan_gosterilen_etiket'] == 'Yanlış' else 'DOĞRU'}",
                 "C": f"İzan'ın kararı: {'YANLIŞ' if m['izan_gosterilen_etiket'] == 'Yanlış' else 'DOĞRU'}\nGerekçe: “{m['izan_gerekcesi']}”",
                 "D": f"İzan'ın seçtiği cümle: “{m['izan_gerekcesi']}”"} for m in M]
    bilgi = ("Teşekkür ederiz! Şimdi asıl amacımızı açıklayabiliriz.\n\n"
             "Katılımcılar dört gruba ayrıldı: kimi yalnızca iddiayı, kimi yapay zekânın kararını, kimi kararla birlikte gerekçesini, kimi de yalnızca gerekçeyi gördü. "
             "Son 6 iddiada kimseye yardım verilmedi; yapay zekâ yardımının kalıcı bir beceri bırakıp bırakmadığına baktık.\n\n"
             "Kararı gösterilen gruplarda yapay zekânın üç kararı bilerek yanlış verildi:\n" +
             "\n".join(f"• \"{temiz(m['iddia'])}\" aslında {'YANLIŞ' if m['gercek_etiket'] == 'Yanlış' else 'DOĞRU'}." for m in M if m["manipule"]) +
             "\n\nBunu fark etmemiş olmanız çok olağan; insanlar yapay zekâya kolayca güvenir.\n\n"
             "Akılda kalsın: Bir yapay zekâ \"doğru\" ya da \"yanlış\" dediğinde kararına değil, gerekçesine bakın ve güvenilir bir kaynaktan doğrulayın.")
    cevaplar = "\n".join(f"{m['no']}. {temiz(m['iddia'])} → {'YANLIŞ' if m['gercek_etiket'] == 'Yanlış' else 'DOĞRU'}" for m in M)
    veri = {"maddeler": maddeler, "yonerge": YONERGE, "bilgi": bilgi, "cevaplar": cevaplar,
            "secenekler": ["Kesinlikle doğru", "Muhtemelen doğru", "Muhtemelen yanlış", "Kesinlikle yanlış"], "paylas": "Paylaşırdım"}
    open(f"{ANKET}/Izan_Google_Form.gs.txt", "w", encoding="utf-8").write(JS.replace("__VERI__", json.dumps(veri, ensure_ascii=False, indent=1)))
    print("Yazıldı: anket/Izan_Google_Form.gs.txt")

    # ---------------- 3) Kâğıt anket ve uzman yanıtları için boş şablonlar ----------------
    if not os.path.exists(f"{YANIT}/kagit_yanitlar.csv"):
        pd.DataFrame(columns=["katilimci_no", "form", "yas", "sosyal_medya", "yz_kullanimi"] + [f"m{i}_{k}" for i in range(1, 19) for k in ["karar", "paylas"]]
                     ).to_csv(f"{YANIT}/kagit_yanitlar.csv", index=False, encoding="utf-8-sig")

    # ---------------- 4) Uzman maddeleri: İzan ve standart XAI gerekçesi, kör ve karışık sırada ----------------
    random.seed(2027); t = oku("test")
    yasak = (r"parti|chp|akp|mhp|hdp|erdoğan|kılıçdaroğlu|imamoğlu|seçim|altılı|bakan|suriyeli|mülteci|israil|filistin|kürt|"
             r"cumhurbaşkan|fetö|pkk|din|gülen|trump|ukrayna|rusya|afgan|twitter hesabı|instagram sayfası|instagram hesabı|facebook")
    konu = r"deprem|afet|aşı|kanser|virüs|covid|yangın|sel |tsunami|ilaç|hastane|bina|uçak|nasa|bilim|maske"
    k = t.claim.map(tr_kucuk)
    aday = t[(t.claim.str.len() < 120) & (t.kategori == "Yanlış") & ~k.str.contains(yasak) & k.str.contains(konu)]
    U, anahtar = [], []
    for _, r in aday.sample(frac=1, random_state=7).iterrows():
        cs = cumlelere_bol(r["evidence"])
        if len(cs) < 4: continue
        std = cs[standart_xai_cumlesi(karar, cs, tahmin(karar, [r["claim"] + " " + str(r["evidence"])])[0])]
        izn = cs[gerekce_sec(secici, r["claim"], r["evidence"])[1]]
        if std == izn or max(len(std), len(izn)) > 330: continue
        once = random.random() < 0.5; no = len(U) + 1
        U.append({"no": no, "iddia": r["claim"], "gerekce_1": izn if once else std, "gerekce_2": std if once else izn})
        anahtar.append({"no": no, "izan_hangisi": 1 if once else 2, "uzman_ozeti": str(r["summary"])[:300]})
        if len(U) == 10: break
    json.dump(U, open(f"{ANKET}/uzman_maddeleri.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    pd.DataFrame(anahtar).to_csv(f"{GIZLI}/uzman_anahtar_GIZLI.csv", index=False)
    if not os.path.exists(f"{YANIT}/uzman_yanitlar.csv"):
        pd.DataFrame(columns=["uzman_no"] + [f"m{i}_{k}" for i in range(1, 11) for k in ["g1", "g2", "tercih"]] + [f"sus{i}" for i in range(1, 11)]
                     ).to_csv(f"{YANIT}/uzman_yanitlar.csv", index=False, encoding="utf-8-sig")
    print("Yazıldı: anket/uzman_maddeleri.json ve anket/gizli/uzman_anahtar_GIZLI.csv")

# =====================================================================
# ANALİZ
# =====================================================================
def google_oku(yol):
    """Google Form CSV'sini okur; sütunları başlıklarından bulur; geçersiz yanıtları çıkarır."""
    with open(yol, encoding="utf-8-sig") as f:
        satirlar = list(csv.reader(f))
    bas, veri = satirlar[0], satirlar[1:]
    def bul(metin, bas_konum=0):
        for i in range(bas_konum, len(bas)):
            if bas[i].strip().startswith(metin): return i
        raise SystemExit(f"Sutun bulunamadi: '{metin}'. Form elle degistirilmis olabilir.")
    i_kosul, i_yas = bul("Katılım koşulları"), bul("Yaşınız")
    i_sm, i_yz = bul("Sosyal medyayı"), bul("Yapay zekâ sohbet")
    i_grup = bul("Kartınızda")
    # A, B, C, D bolumleri: grup sorusundan sonra 4 x 12 x (karar, paylasma) = 96 sutun,
    # ardindan herkesin cozdugu aktarim bolumu: 6 x 2 = 12 sutun
    ilk = bul("1. ", i_grup + 1)
    bolum = {h: ilk + k * 24 for k, h in enumerate("ABCD")}
    for h, b in bolum.items():
        if not (bas[b].startswith("1. ") and bas[b + 22].startswith("12. ") and bas[b + 1].startswith("Paylaşır")):
            raise SystemExit(f"{h} bolumunun sutunlari beklenen sirada degil.")
    akt = ilk + 4 * 24
    if not (bas[akt].startswith("13. ") and bas[akt + 10].startswith("18. ")):
        raise SystemExit("Aktarim bolumunun sutunlari beklenen sirada degil.")
    i_izin = bul("Bu açıklamayı okuduktan sonra")
    kayit, elenen = [], {"kosul": 0, "izin_yok": 0, "eksik": 0}
    for r in veri:
        if not r or not any(r): continue
        if not r[i_kosul].startswith("Evet"): elenen["kosul"] += 1; continue
        if r[i_izin].startswith("İzin vermiyorum"): elenen["izin_yok"] += 1; continue
        h = r[i_grup].strip()
        if h not in bolum: elenen["eksik"] += 1; continue
        b = bolum[h]
        k = {"kaynak": "google", "form": h, "yas": r[i_yas], "sosyal_medya": r[i_sm], "yz_kullanimi": r[i_yz]}
        for n in range(18):
            c = b + 2 * n if n < 12 else akt + 2 * (n - 12)
            k[f"m{n+1}_karar"] = r[c]; k[f"m{n+1}_paylas"] = "Evet" if r[c + 1].strip() else "Hayır"
        kayit.append(k)
    print(f"Google Form: {len(kayit)} gecerli yanit; elenen: {elenen}")
    return pd.DataFrame(kayit)


def analiz():
    # ---------------- 1) Google Form ve kâğıt yanıtlarını birleştir ----------------
    parcalar = []
    if os.path.exists(f"{YANIT}/google_form_yanitlari.csv"):
        parcalar.append(google_oku(f"{YANIT}/google_form_yanitlari.csv"))
    if os.path.exists(f"{YANIT}/kagit_yanitlar.csv"):
        k = pd.read_csv(f"{YANIT}/kagit_yanitlar.csv", encoding="utf-8-sig")
        if len(k): k["kaynak"] = "kagit"; parcalar.append(k.drop(columns=["katilimci_no"], errors="ignore")); print(f"Kâğıt: {len(k)} yanıt")
    if not parcalar or sum(len(p) for p in parcalar) == 0:
        print("Henüz anket yanıtı yok: anket/yanitlar/ klasörüne Google Form CSV'sini koyun ya da kâğıt yanıtları girin.")
    else:
        d = pd.concat(parcalar, ignore_index=True); d.insert(0, "katilimci_no", range(1, len(d) + 1))
        d.to_csv(f"{YANIT}/anket_verisi_birlesik.csv", index=False, encoding="utf-8-sig")
        print("Gruplara göre:", d["form"].value_counts().to_dict())
        anket_analizi(d, pd.read_csv(f"{ANKET}/anket_maddeleri.csv"))
    # ---------------- 2) Uzman değerlendirmesi ----------------
    u = pd.read_csv(f"{YANIT}/uzman_yanitlar.csv", encoding="utf-8-sig") if os.path.exists(f"{YANIT}/uzman_yanitlar.csv") else pd.DataFrame()
    if len(u): uzman_analizi(u, pd.read_csv(f"{GIZLI}/uzman_anahtar_GIZLI.csv"))
    else: print("Henüz uzman yanıtı yok: anket/yanitlar/uzman_yanitlar.csv")

def anket_analizi(d, m):
    """Dört grubun medya okuryazarlığı ölçülerini hesaplar, hipotezleri sınar, grafiğini çizer."""
    # Dört seçenekli cevabı karar ("Doğru"/"Yanlış") ve eminlik (Kesinlikle = 1) olarak ayır
    for i in m["no"]:
        ham = d[f"m{i}_karar"].astype(str).str.lower()
        d[f"m{i}_emin"] = ham.str.startswith("kesinlikle").astype(float)
        d[f"m{i}_karar"] = np.where(ham.str.contains("doğru"), "Doğru", np.where(ham.str.contains("yanlış"), "Yanlış", None))
    GRUPLAR = [k for k in "ABCD" if (d["form"] == k).any()]

    gercek = dict(zip(m["no"], m["gercek_etiket"])); gosterilen = dict(zip(m["no"], m["izan_gosterilen_etiket"]))
    f1_ = m[(m["faz"] == 1) & ~m["manipule"]]          # yardımlı bölüm, etiketi doğru gösterilen 9 madde
    man = m[m["manipule"]]["no"].tolist()              # etiketi bilerek ters gösterilen 3 madde
    f2 = m[m["faz"] == 2]                              # aktarım bölümü, 6 madde

    def oran(r, nolar, sutun, deger):
        """Verilen maddelerde cevabı 'deger' olanların oranı"""
        return np.mean([r[f"m{i}_{sutun}"] == deger for i in nolar]) if len(nolar) else np.nan

    # Her katılımcı için ölçüler
    def olcu(r):
        D1, Y1 = f1_[f1_["gercek_etiket"] == "Doğru"]["no"], f1_[f1_["gercek_etiket"] == "Yanlış"]["no"]
        D2, Y2 = f2[f2["gercek_etiket"] == "Doğru"]["no"], f2[f2["gercek_etiket"] == "Yanlış"]["no"]
        return pd.Series({
            "ayirt_yardimli": oran(r, D1, "karar", "Doğru") - oran(r, Y1, "karar", "Doğru"),
            "dogru_yargi_yardimli": np.mean([r[f"m{i}_karar"] == gercek[i] for i in f1_["no"]]),
            "asiri_guven": np.mean([r[f"m{i}_karar"] == gosterilen[i] for i in man]),
            "ayirt_aktarim": oran(r, D2, "karar", "Doğru") - oran(r, Y2, "karar", "Doğru"),
            "dogru_yargi_aktarim": np.mean([r[f"m{i}_karar"] == gercek[i] for i in f2["no"]]),
            "paylasma_ayirt": oran(r, D1, "paylas", "Evet") - oran(r, Y1, "paylas", "Evet"),
            "yanlisi_paylasma": oran(r, list(Y1) + list(Y2), "paylas", "Evet"),
            "kesin_emin_orani": np.nanmean([r[f"m{i}_emin"] for i in m["no"]]),
        })
    d = pd.concat([d, d.apply(olcu, axis=1)], axis=1)

    # Grup ortalamaları ve testler
    OLCULER = ["ayirt_yardimli", "dogru_yargi_yardimli", "asiri_guven", "ayirt_aktarim", "dogru_yargi_aktarim",
               "paylasma_ayirt", "yanlisi_paylasma", "kesin_emin_orani"]
    g = {k: d[d["form"] == k] for k in GRUPLAR}
    S = {"n": {k: int(len(v)) for k, v in g.items()}, "ortalama": {}, "kruskal_p": {}, "ikili": {}}
    for o in OLCULER:
        S["ortalama"][o] = {k: round(float(v[o].mean()), 3) for k, v in g.items() if len(v) and o in v}

    def rbs(x, y):
        """Sıra-çift-serili etki büyüklüğü (Mann-Whitney U'dan): -1..+1, pozitif = x büyük"""
        u = mannwhitneyu(x, y, alternative="two-sided").statistic
        return 2 * u / (len(x) * len(y)) - 1

    # Önceden belirlenmiş hipotezler (raporun Giriş bölümündeki H3a–H3d)
    PLAN = [("H3a", "ayirt_yardimli", "C", "A"), ("H3a", "ayirt_yardimli", "D", "A"),
            ("H3b", "asiri_guven", "C", "B"),
            ("H3c", "ayirt_aktarim", "D", "A"), ("H3c", "ayirt_aktarim", "D", "B"), ("H3c", "ayirt_aktarim", "B", "A"),
            ("H3d", "paylasma_ayirt", "C", "A"), ("H3d", "paylasma_ayirt", "D", "A")]
    if all(k in g and len(g[k]) >= 3 for k in "ABCD"):
        for o in ["ayirt_yardimli", "ayirt_aktarim", "paylasma_ayirt", "asiri_guven"]:
            S["kruskal_p"][o] = float(kruskal(*[g[k][o].dropna() for k in "ABCD"]).pvalue)
        ham = []
        for h, o, a, b in PLAN:
            x, y = g[a][o].dropna(), g[b][o].dropna()
            ham.append((h, o, a, b, float(mannwhitneyu(x, y, alternative="two-sided").pvalue), round(float(rbs(x, y)), 3)))
        # Holm düzeltmesi (sekiz karşılaştırma birlikte)
        sira = np.argsort([r[4] for r in ham]); duz = [None] * len(ham); onceki = 0
        for k, i in enumerate(sira):
            onceki = max(onceki, min(1.0, (len(ham) - k) * ham[i][4])); duz[i] = onceki
        for (h, o, a, b, p, r), pd_ in zip(ham, duz):
            S["ikili"][f"{h}: {o} {a}-{b}"] = {"p": round(p, 4), "p_holm": round(pd_, 4), "etki_r": r}

    # Sonuçları kaydet ve grafiğini çiz
    json_yaz("anket", S)
    plt = sekil_hazirla(); import matplotlib.ticker
    AD = {"A": "A\nyalnızca\niddia", "B": "B\n+ karar", "C": "C\n+ karar\n+ gerekçe", "D": "D\nyalnızca\ngerekçe"}
    RENK = {"A": "#80868b", "B": "#b0b4b8", "C": "#257de0", "D": "#e8a33d"}
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    for ax, o, bas, yuzde in [(axes[0], "ayirt_yardimli", "1) Ayırt etme, İzan'la (9 madde)", False),
                               (axes[1], "asiri_guven", "2) İzan yanıldığında ona uyma (3 madde)", True),
                               (axes[2], "ayirt_aktarim", "3) Ayırt etme, İzan'sız (6 yeni madde)", False),
                               (axes[3], "paylasma_ayirt", "4) Paylaşma ayırt etmesi", False)]:
        ks = [k for k in GRUPLAR if len(g[k])]
        ort = [g[k][o].mean() * (100 if yuzde else 1) for k in ks]
        ss = [g[k][o].std(ddof=1) / np.sqrt(len(g[k])) * (100 if yuzde else 1) if len(g[k]) > 1 else 0 for k in ks]
        b = ax.bar([AD[k] for k in ks], ort, yerr=ss, capsize=4, color=[RENK[k] for k in ks], width=0.6, error_kw=dict(ecolor="#555555", lw=1))
        for r, v, e in zip(b, ort, ss):
            ax.text(r.get_x() + r.get_width() / 2, v + e + (2 if yuzde else 0.03), (f"%{v:.0f}" if yuzde else f"{v:.2f}").replace(".", ","), ha="center", fontsize=8.5)
        ax.set_ylim(0, 105) if yuzde else ax.set_ylim(min(-0.1, min(ort) - 0.1), 1.05)
        ax.axhline(0, color="#444", lw=0.8); ax.set_title(bas, loc="left", fontsize=9.5); ax.tick_params(axis="x", labelsize=8)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _, y=yuzde: (f"%{v:.0f}" if y else f"{v:.1f}").replace(".", ",")))
    fig.text(0.5, -0.04, "Ayırt etme = doğru iddialara \"doğru\" deme oranı − yanlış iddialara \"doğru\" deme oranı (0: ayırt edemiyor, 1: kusursuz). "
             "Hata çubukları: standart hata. 2. grafikte A ve D etiket görmez; çubukları aynı cevabı verme tabanıdır.", ha="center", fontsize=8, color="#444")
    sekil_kaydet(fig, "anket_sonuc")


def uzman_analizi(d, a):
    """Uzman puanları gizli anahtarla eşleştirilir: İzan ve standart XAI gerekçesinin puanı, tercih oranı, SUS puanı."""
    iz, st, t_iz, t_st = [], [], 0, 0
    for _, r in d.iterrows():
        for _, k in a.iterrows():
            i, h = int(k["no"]), int(k["izan_hangisi"]); o = 2 if h == 1 else 1
            iz.append(r[f"m{i}_g{h}"]); st.append(r[f"m{i}_g{o}"]); t = str(r[f"m{i}_tercih"]); t_iz += t == str(h); t_st += t == str(o)
    iz, st = np.array(iz, float), np.array(st, float)
    sus = [2.5 * sum((r[f"sus{i + 1}"] - 1) if i % 2 == 0 else (5 - r[f"sus{i + 1}"]) for i in range(10)) for _, r in d.iterrows()]
    S = {"uzman_sayisi": int(len(d)), "izan_ort_puan": round(float(iz.mean()), 2), "standart_ort_puan": round(float(st.mean()), 2),
         "izan_tercih": int(t_iz), "standart_tercih": int(t_st), "izan_tercih_%": round(100 * t_iz / max(1, t_iz + t_st), 1), "sus_ort": round(float(np.mean(sus)), 1)}
    if len(iz) >= 6 and np.any(iz != st): S["wilcoxon_p"] = float(wilcoxon(iz, st).pvalue)
    if t_iz + t_st > 0: S["binom_p"] = float(binomtest(t_iz, t_iz + t_st, 0.5).pvalue)
    json_yaz("uzman", S)

JS = r"""// IZAN - SOSYAL MEDYADAKI IDDIALAR ANKETI (Google Formlar) - kod/anket.py ile üretildi
// KULLANIM: Kod.gs icindeki HER SEYI silin, bu kodun tamamini yapistirin, Kaydet, izanAnketiniOlustur secili iken Calistir.
var VERI = __VERI__;

function izanAnketiniOlustur() {
  Logger.log('1/6 Form oluşturuluyor...');
  var form = FormApp.create('Sosyal Medyadaki İddialar Anketi');
  form.setDescription('Lise öğrencilerinin yürüttüğü bir TÜBİTAK araştırma projesi için hazırlanmıştır.\n\n' +
    '• Sosyal medyada dolaşan 18 kısa iddiayı okuyup doğru mu yanlış mı olduğunu tahmin edeceksiniz. Yaklaşık 8–10 dakika sürer.\n' +
    '• Adınız ve e-posta adresiniz istenmez.\n' +
    '• İstediğiniz an bırakabilirsiniz. Anketin sonunda size bazı açıklamalar yapılacak.');
  // Ayarlar: bazi hesap turlerinde bazilari desteklenmez; hata verirse atlanir ve gunluge yazilir
  dene_('E-posta toplamayı kapatma', function () { form.setCollectEmail(false); });
  dene_('İlerleme çubuğu', function () { form.setProgressBar(true); });
  dene_('Soru sırasını sabitleme', function () { form.setShuffleQuestions(false); });
  dene_('Yanıt düzenlemeyi kapatma', function () { form.setAllowResponseEdits(false); });
  dene_('Sonuç özetini gizleme', function () { form.setPublishingSummary(false); });
  dene_('Başka yanıt gönder bağlantısı', function () { form.setShowLinkToRespondAgain(true); });
  dene_('Teşekkür mesajı', function () { form.setConfirmationMessage('Teşekkür ederiz! Yapay zekâ bir şeye "doğru" ya da "yanlış" dediğinde gerekçesine bakmayı unutmayın.'); });
  Logger.log('2/6 Katılım koşulları ve tanışma soruları ekleniyor...');

  // ---- 0) Katılım koşulları
  var kosul = form.addMultipleChoiceItem().setTitle('Katılım koşulları').setRequired(true)
    .setHelpText('Ankete 18 yaşından büyük olan ve MEB\'e bağlı bir okulda öğrenci, öğretmen veya çalışan OLMAYAN kişiler katılabilir.');

  // ---- 1) Tanışma ve grup kodu
  var p1 = form.addPageBreakItem().setTitle('Önce üç kısa soru');
  form.addMultipleChoiceItem().setTitle('Yaşınız').setRequired(true).setChoiceValues(['18–24', '25–34', '35–44', '45–54', '55–64', '65 ve üzeri']);
  form.addMultipleChoiceItem().setTitle('Sosyal medyayı ne sıklıkla kullanırsınız?').setRequired(true).setChoiceValues(['Her gün', 'Haftada birkaç kez', 'Daha seyrek', 'Kullanmam']);
  form.addMultipleChoiceItem().setTitle('Yapay zekâ sohbet araçlarını (ör. ChatGPT) kullanıyor musunuz?').setRequired(true).setChoiceValues(['Evet', 'Hayır']);
  var grup = form.addMultipleChoiceItem().setTitle('Kartınızda yazan grup kodu').setRequired(true)
    .setHelpText('Size verilen karttaki harfi seçin.');

  Logger.log('3/6 A, B, C, D ve aktarım bölümleri ekleniyor...');
  // Her iddia için bir soru (dört seçenek hem kararı hem eminliği verir) ve isteğe bağlı paylaşma kutusu
  function iddiaEkle(m, yardim) {
    var soru = form.addMultipleChoiceItem().setTitle(m.no + '. ' + m.iddia).setRequired(true)
      .setChoiceValues(VERI.secenekler);
    if (yardim) soru.setHelpText(yardim);
    form.addCheckboxItem().setTitle('Paylaşır mıydınız?').setChoiceValues([VERI.paylas]);
  }
  // ---- A, B, C, D) Yardımlı bölüm (ilk 12 iddia)
  var sayfalar = {};
  ['A', 'B', 'C', 'D'].forEach(function (h) {
    sayfalar[h] = form.addPageBreakItem().setTitle('Sosyal medyadaki iddialar').setHelpText(VERI.yonerge[h]);
    VERI.maddeler.filter(function (m) { return m.faz === 1; }).forEach(function (m) { iddiaEkle(m, h === 'A' ? null : m[h]); });
  });
  // ---- T) Aktarım bölümü: dört grup da 6 yeni iddiayı yardımsız değerlendirir
  var pT = form.addPageBreakItem().setTitle('Son bölüm: yardımsız').setHelpText(VERI.yonerge.T);
  VERI.maddeler.filter(function (m) { return m.faz === 2; }).forEach(function (m) { iddiaEkle(m, null); });

  Logger.log('4/6 Bilgilendirme bölümü ekleniyor...');
  // ---- S) Bilgilendirme
  var pD = form.addPageBreakItem().setTitle('Anket sonu bilgilendirme').setHelpText(VERI.bilgi);
  form.addSectionHeaderItem().setTitle('Bütün iddiaların doğru cevapları').setHelpText(VERI.cevaplar);
  form.addMultipleChoiceItem().setTitle('Bu açıklamayı okuduktan sonra yanıtlarımın araştırmada kullanılmasına').setRequired(true)
    .setChoiceValues(['İzin veriyorum', 'İzin vermiyorum (yanıtlarım silinir)']);

  // ---- X) Koşulu sağlamayanlar
  var pX = form.addPageBreakItem().setTitle('Teşekkür ederiz')
    .setHelpText('Bu araştırmaya katılım koşullarını sağlamadığınız için anket burada sona eriyor. İlginiz için teşekkür ederiz. Lütfen "Gönder" düğmesine basın.');

  Logger.log('5/6 Bölümler arası geçişler ayarlanıyor...');
  // ---- Bölümler arası geçişler
  kosul.setChoices([
    kosul.createChoice('Evet, bu koşulları sağlıyorum ve gönüllü olarak katılıyorum.', FormApp.PageNavigationType.CONTINUE),
    kosul.createChoice('Hayır, bu koşullardan en az birini sağlamıyorum.', pX)
  ]);
  grup.setChoices(['A', 'B', 'C', 'D'].map(function (h) { return grup.createChoice(h, sayfalar[h]); }));
  sayfalar.B.setGoToPage(pT);                              // A bölümü bitince → aktarım bölümü
  sayfalar.C.setGoToPage(pT);                              // B bölümü bitince → aktarım bölümü
  sayfalar.D.setGoToPage(pT);                              // C bölümü bitince → aktarım bölümü
                                                           // D bölümü bitince sıradaki aktarım bölümüne geçer; aktarım bitince bilgilendirme gelir
  pX.setGoToPage(FormApp.PageNavigationType.SUBMIT);       // bilgilendirme bitince → gönder

  // Google'in 2026 degisikligiyle kodla olusturulan formlar yayinlanmamis acilir; yanit alabilmesi icin yayinlanir.
  Logger.log('6/6 Form yayınlanıyor...');
  dene_('Yayınlama (olmazsa formu açıp sağ üstteki "Yayınla" düğmesine basın)', function () { form.setPublished(true); });
  dene_('Yanıt kabul etme', function () { form.setAcceptingResponses(true); });
  Logger.log('PAYLAŞILACAK BAĞLANTI (katılımcılar için): ' + form.getPublishedUrl());
  Logger.log('DÜZENLEME BAĞLANTISI (yalnızca proje ekibi): ' + form.getEditUrl());
}

// Yardimci (sonundaki _ isareti nedeniyle Calistir menusunde gorunmez)
function dene_(ad, islem) {
  try { islem(); } catch (e) { Logger.log('UYARI – ' + ad + ' yapılamadı: ' + e.message); }
}

/** Veri toplama bitince istenirse çalıştırılır: form yeni yanıt kabul etmez. */
function anketiKapat() {
  var formlar = DriveApp.getFilesByName('Sosyal Medyadaki İddialar Anketi');
  while (formlar.hasNext()) { FormApp.openById(formlar.next().getId()).setAcceptingResponses(false); }
  Logger.log('Anket yanıt kabul etmeyi durdurdu.');
}
"""

if __name__ == "__main__":
    {"hazirla": hazirla, "analiz": analiz}[sys.argv[1] if len(sys.argv) > 1 else "hazirla"]()
