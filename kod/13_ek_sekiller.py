"""
13_ek_sekiller.py  —  DİYAGRAMLAR VE EK ŞEKİLLER
================================================

AMAÇ (bu dosya ne işe yarar?)
  Araştırma akışı ve İzan mimarisi diyagramları ile rapordaki ve eklerdeki
  diğer şekilleri (karmaşıklık matrisi, platform matrisi, sağlamlık, zaman
  kayması vb.) çizer.

BASİTÇE ANLATIRSAK
  Bütün deney sonuçlarını okuyup her biri için anlaşılır bir resim çizen
  dosya. Raporda gördüğün şekillerin çoğu buradan çıkar.

NE GİRER? (girdi)
  - cikti/ altındaki deney sonuç dosyaları ve modeller
  - veri/fctr.csv
  - veri/test.csv

NE ÇIKAR? (çıktı)
  - cikti/sekiller/diyagram_*.png ve ek_*.png

NASIL ÇALIŞTIRILIR?
  python kod/13_ek_sekiller.py   (Colab defteri, adım 12)

AYRINTILAR
  Bu dosya deney sonuclarindan ve modellerden asagidaki sekilleri uretir.
  Hicbir sayi elle yazilmaz; hepsi cikti/ klasorundeki sonuc dosyalarindan
  ve egitilmis modellerden okunur. Colab'da calistirildiginda sekiller
  Drive'daki cikti/sekiller klasorune kaydedilir.
    diyagram_arastirma_akisi  - projenin arastirma tasarimi
    diyagram_izan_mimarisi    - Izan uygulamasinin calisma akisi
    ek_sinif_yil              - yillara gore iddia ve sinif dagilimi
    ek_karmasiklik            - iki modelin karmasiklik matrisi
    ek_kelimeler              - kara kutunun en cok dayandigi kelimeler
    ek_platform_matrisi       - hangi platform degisimi karari ne siklikla degistiriyor
    ek_gerekce_dagilim        - gerekce skorlarinin dagilimi (iki olcut)
    ek_kisayol_kapatma        - kisayolu kapatma denemeleri
    ek_zaman                  - zaman kaymasi
    ek_berturk                - BERTurk karsilastirmasi (berturk_sonuc.json varsa)
"""
import sys, os, re, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker as mtick
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import confusion_matrix
from ortak import tr_kucuk, cumlelere_bol, kelimeler, f1

C = f"{KOK}/cikti"; S = f"{C}/sekiller"; os.makedirs(S, exist_ok=True)
VURGU, GRI, KOYU, YAZI, ACIK = "#257de0", "#80868b", "#1f3a5f", "#333333", "#e8f1fc"
SINIF_RENK = {"Yanlış": "#257de0", "Belirsiz/Karışık": "#f47230", "Doğru": "#00b894"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#bbbbbb", "axes.labelcolor": YAZI, "xtick.color": YAZI, "ytick.color": YAZI,
                     "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titlecolor": YAZI})
virgul = mtick.FuncFormatter(lambda x, _: f"{x:g}".replace(".", ","))

# Şekli 300 dpi (baskı kalitesi) kaydeden yardımcı.
def kaydet(fig, ad):
    fig.tight_layout(); fig.savefig(f"{S}/{ad}.png", dpi=300, facecolor="white"); plt.close(fig); print("  ", ad)
def etiketle(ax, cubuklar, bicim="{:.1f}"):
    for r in cubuklar:
        v = r.get_height()
        ax.text(r.get_x() + r.get_width() / 2, v, bicim.format(v).replace(".", ","), ha="center", va="bottom", fontsize=8.5, color=YAZI)

# ---------------- Diyagramlar ----------------
def kutu(ax, x, y, w, h, metin, renk, yazi_renk="white", boyut=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=renk, ec="none"))
    ax.text(x + w / 2, y + h / 2, metin, ha="center", va="center", color=yazi_renk, fontsize=boyut, linespacing=1.35)
def ok(ax, x1, y1, x2, y2, metin=None):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.3, shrinkA=2, shrinkB=2))
    if metin: ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, metin, ha="center", fontsize=8, color="#555555")

fig, ax = plt.subplots(figsize=(10, 4.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 4.6); ax.axis("off")
kutu(ax, 0.1, 2.9, 2.2, 1.2, "FCTR veri seti\n3238 doğrulanmış iddia\n(3 doğrulama kuruluşu)", "#cfd8e3", YAZI)
kutu(ax, 0.1, 0.9, 2.2, 1.2, "Resmî dezenformasyon\nbültenleri\n(dış test + arşiv)", "#cfd8e3", YAZI)
deneyler = [("Deney 1 — Shortcut\nKara kutu kopya\nçekiyor mu?", 3.55), ("Deney 2 — Gerekçe\nUzmanla örtüşüyor mu?", 2.55),
            ("Deney 3 — Genelleme\nZaman, yeni kaynak,\nafet", 1.55), ("Deney 4 — İnsan\nGerekçe aşırı güveni\nazaltıyor mu?", 0.55)]
for metin, y in deneyler:
    kutu(ax, 3.2, y, 2.6, 0.85, metin, VURGU, boyut=8.8)
    ok(ax, 2.3, 3.5 if y > 2 else 1.5, 3.2, y + 0.42)
kutu(ax, 6.7, 1.75, 1.6, 1.2, "Bulgular\n+ istatistik\n(güven aralığı,\np değeri)", "#cfd8e3", YAZI, 8.8)
kutu(ax, 8.6, 1.75, 1.3, 1.2, "Ürün\nİZAN", KOYU, boyut=11)
for _, y in deneyler: ok(ax, 5.8, y + 0.42, 6.7, 2.35)
ok(ax, 8.3, 2.35, 8.6, 2.35)
ax.set_title("Araştırma tasarımı: dört deney, bir ürün", fontsize=12)
kaydet(fig, "diyagram_arastirma_akisi")

fig, ax = plt.subplots(figsize=(10, 5.2)); ax.set_xlim(0, 10); ax.set_ylim(0, 5.2); ax.axis("off")
kutu(ax, 0.1, 3.9, 1.8, 0.9, "Metin\n(iddia)", "#cfd8e3", YAZI)
kutu(ax, 0.1, 2.75, 1.8, 0.9, "Fotoğraf\n→ Türkçe OCR", "#cfd8e3", YAZI)
kutu(ax, 0.1, 1.6, 1.8, 0.9, "Video / ses\n→ Whisper", "#cfd8e3", YAZI)
kutu(ax, 2.4, 2.75, 1.7, 0.9, "İddia metni", GRI)
for y in (4.35, 3.2, 2.05): ok(ax, 1.9, y, 2.4, 3.2)
kutu(ax, 4.6, 2.75, 1.9, 0.9, "Anlam vektörü\n(384 boyut)", VURGU)
ok(ax, 4.1, 3.2, 4.6, 3.2)
kutu(ax, 4.6, 4.05, 1.9, 0.9, "Arşiv\n4362 doğrulanmış iddia", "#cfd8e3", YAZI, 8.8)
ok(ax, 5.55, 4.05, 5.55, 3.65)
kutu(ax, 7.0, 3.9, 2.9, 1.1, "Benzerlik ≥ 0,70:\nDoğrulayıcıların kararı\n+ \"Aynı iddia mı?\" onayı", VURGU, boyut=8.8)
kutu(ax, 7.0, 1.5, 2.9, 1.1, "Benzer iddia yok:\nKullanıcının haber metni\n→ İzan karar modeli", GRI, boyut=8.8)
ok(ax, 6.5, 3.35, 7.0, 4.3); ok(ax, 6.5, 3.0, 7.0, 2.2)
ax.text(6.62, 3.95, "eşleşme", fontsize=8, color="#555555", rotation=60); ax.text(6.58, 2.35, "eşleşme yok", fontsize=8, color="#555555", rotation=-60)
kutu(ax, 4.0, 0.2, 5.9, 1.0, "Uzmanlardan öğrenen gerekçe seçici\nkanıttaki gerekçe cümlesini SARI ile işaretler\n\"Kararı değil, gerekçeyi okuyun.\"", KOYU, boyut=8.8)
ok(ax, 9.6, 3.9, 9.6, 1.2); ok(ax, 8.45, 1.5, 8.45, 1.2)
ax.set_title("İzan nasıl çalışır?", fontsize=12)
kaydet(fig, "diyagram_izan_mimarisi")

# ---------------- Veri: yillara gore sinif dagilimi ----------------
df = pd.read_csv(f"{KOK}/veri/fctr.csv", sep="\t")
harita = {"yanlış": "Yanlış", "çoğunlukla yanlış": "Yanlış", "doğru": "Doğru", "çoğunlukla doğru": "Doğru"}
df["kategori"] = df["label"].map(harita).fillna("Belirsiz/Karışık")
df["yil"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce").dt.year
tab = pd.crosstab(df["yil"], df["kategori"])[["Yanlış", "Belirsiz/Karışık", "Doğru"]]
fig, ax = plt.subplots(figsize=(7, 3.4)); alt = np.zeros(len(tab))
for s in tab.columns:
    ax.bar(tab.index.astype(str), tab[s], bottom=alt, color=SINIF_RENK[s], label=s, width=0.6, edgecolor="white", linewidth=1.5); alt += tab[s].values
for x, t in zip(tab.index.astype(str), alt): ax.text(x, t, str(int(t)), ha="center", va="bottom", fontsize=8.5)
ax.set_ylabel("İddia sayısı"); ax.legend(frameon=False, ncol=3, loc="upper left"); ax.yaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True)
ax.set_title("FCTR: yıllara göre doğrulanan iddialar ve sınıfları")
kaydet(fig, "ek_sinif_yil")

# ---------------- Karmasiklik matrisleri ----------------
test = pd.read_csv(f"{KOK}/veri/test.csv"); SIRA = ["Yanlış", "Belirsiz/Karışık", "Doğru"]
m0, v0 = joblib.load(f"{C}/model.joblib"), joblib.load(f"{C}/vektorlestirici.joblib")
k = joblib.load(f"{C}/karar_modeli.joblib")
t0 = m0.predict(v0.transform(test["claim"])); t1 = k["model"].predict(k["vek"].transform(test["claim"] + " " + test["evidence"].astype(str)))
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, t, bas in zip(axes, [t0, t1], ["Kara kutu (sadece iddia)", "İzan karar modeli (iddia + kanıt)"]):
    cm = confusion_matrix(test["kategori"], t, labels=SIRA); oran = cm / cm.sum(1, keepdims=True)
    ax.imshow(oran, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i,j]}\n(%{100*oran[i,j]:.0f})", ha="center", va="center", fontsize=8.5, color="white" if oran[i, j] > 0.55 else YAZI)
    ax.set_xticks(range(3), ["Yanlış", "Belirsiz", "Doğru"]); ax.set_yticks(range(3), ["Yanlış", "Belirsiz", "Doğru"])
    ax.set_xlabel("Model tahmini"); ax.set_ylabel("Gerçek etiket"); ax.set_title(bas, fontsize=10)
    for sp in ax.spines.values(): sp.set_visible(False)
kaydet(fig, "ek_karmasiklik")

# ---------------- Kara kutunun en etkili kelimeleri ----------------
ad = np.array(v0.get_feature_names_out())
fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
for ax, s in zip(axes, SIRA):
    j = list(m0.classes_).index(s); idx = np.argsort(m0.coef_[j])[-8:]
    ax.barh(ad[idx], m0.coef_[j][idx], color=SINIF_RENK[s], height=0.6)
    ax.set_title(f"{s.split('/')[0]} sınıfını destekleyen", fontsize=9.5); ax.xaxis.set_major_formatter(virgul); ax.tick_params(axis="y", labelsize=8.5)
fig.suptitle("Kara kutu modelin en çok dayandığı kelimeler (katsayı)", x=0.01, ha="left", fontsize=11, color=YAZI)
kaydet(fig, "ek_kelimeler")

# ---------------- Platform degisim matrisi ----------------
PL = ["Twitter", "Instagram", "Facebook", "TikTok", "YouTube", "WhatsApp", "Telegram"]
desen = re.compile(r"\b(" + "|".join(PL) + r")", re.IGNORECASE)
o = test[test["claim"].str.contains(desen)]
mat = np.full((len(PL), len(PL)), np.nan); say = {}
for kaynak in PL:
    alt_k = o[o["claim"].str.contains(rf"\b{kaynak}", case=False)]
    if len(alt_k) == 0: continue
    say[kaynak] = len(alt_k); asil = m0.predict(v0.transform(alt_k["claim"]))
    for jj, hedef in enumerate(PL):
        if hedef == kaynak: continue
        yeni = m0.predict(v0.transform(alt_k["claim"].map(lambda s: desen.sub(hedef, s))))
        mat[PL.index(kaynak), jj] = 100 * np.mean(yeni != asil)
satir = [p for p in PL if say.get(p, 0) >= 5]   # 5ten az iddiasi olan platformlar yaniltici olur, gosterilmez
M = mat[[PL.index(p) for p in satir]]
fig, ax = plt.subplots(figsize=(7.4, 0.55 * len(satir) + 1.6))
ax.imshow(np.nan_to_num(M, nan=0), cmap="Blues", vmin=0, vmax=max(40, np.nanmax(M)), aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, "—" if np.isnan(M[i, j]) else f"%{M[i,j]:.0f}", ha="center", va="center", fontsize=8.5, color="white" if (not np.isnan(M[i, j]) and M[i, j] > 30) else YAZI)
ax.set_xticks(range(len(PL)), PL, fontsize=8.5); ax.set_yticks(range(len(satir)), [f"{p} (n={say[p]})" for p in satir], fontsize=8.5)
ax.set_xlabel("Yerine konan platform"); ax.set_ylabel("İddiadaki platform")
for sp in ax.spines.values(): sp.set_visible(False)
ax.set_title("Platform adı değişince kara kutunun kararının değiştiği iddia oranı\n(test setinde en az 5 iddiası olan platformlar)", fontsize=10)
kaydet(fig, "ek_platform_matrisi")

# ---------------- Gerekce skorlarinin dagilimi ----------------
an = np.load(f"{C}/anlamsal_skorlar.npy")  # sira: izan, standart, ilk, son, rastgele, ust
from izan_cekirdek import Izan
iz = Izan(C); km, kv = k["model"], k["vek"]; lek = {"İzan": [], "Standart XAI": [], "İlk cümle": [], "Rastgele (ort.)": []}
for _, r in test.iterrows():
    cs = cumlelere_bol(r["evidence"])
    if len(cs) < 3: continue
    karar = km.predict(kv.transform([r["claim"] + " " + str(r["evidence"])]))[0]
    std = int(np.argmax(kv.transform(cs) @ km.coef_[list(km.classes_).index(karar)])); _, izn = iz.gerekce_sec(r["claim"], r["evidence"])
    duz = kelimeler(r["summary"]) - kelimeler(r["claim"]); sk = [f1(kelimeler(c), duz) for c in cs]
    lek["İzan"].append(sk[izn]); lek["Standart XAI"].append(sk[std]); lek["İlk cümle"].append(sk[0]); lek["Rastgele (ort.)"].append(np.mean(sk))
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, veri, bas in [(axes[0], [lek[k_] for k_ in lek], "Kelime ölçütü: düzeltici bilgiyle örtüşme (F1)"),
                      (axes[1], [an[0], an[1], an[2], an[4]], "Anlam ölçütü: uzman özetiyle kosinüs benzerliği")]:
    b = ax.boxplot(veri, patch_artist=True, widths=0.55, showfliers=False, medianprops=dict(color="white", lw=1.5))
    for p, renk in zip(b["boxes"], [VURGU, GRI, GRI, GRI]): p.set_facecolor(renk); p.set_edgecolor(renk)
    for w in b["whiskers"] + b["caps"]: w.set_color("#999999")
    for i, d in enumerate(veri, 1):
        ust = b["caps"][2 * (i - 1) + 1].get_ydata()[0]
        ax.text(i, ust, f"ort. {np.mean(d):.3f}".replace(".", ","), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(1, 5), list(lek.keys()), fontsize=8.5); ax.set_title(bas, fontsize=9.5); ax.yaxis.set_major_formatter(virgul)
    ax.yaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True)
kaydet(fig, "ek_gerekce_dagilim")

# ---------------- Kisayolu kapatma ----------------
g = json.load(open(f"{C}/guclendirme_sonuc.json"))["A_kisayol_kapatma"]
adlar = ["Kara kutu", "Platform maskeleme", "Karşı-olgusal\nveri çoğaltma"]; kl = ["kara_kutu", "maskeleme", "veri_cogaltma"]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
x = np.arange(3); w = 0.36
b1 = axes[0].bar(x - w / 2, [g[k_]["platform_degisim_orani"] for k_ in kl], w, color=VURGU, label="Platform adı değişince")
b2 = axes[0].bar(x + w / 2, [g[k_]["rastgele_degisim_orani"] for k_ in kl], w, color=GRI, label="Rastgele kelime değişince")
etiketle(axes[0], b1, "%{:.1f}"); etiketle(axes[0], b2, "%{:.1f}")
axes[0].set_xticks(x, adlar, fontsize=8.5); axes[0].set_ylabel("Kararın değiştiği deneme (%)"); axes[0].legend(frameon=False, fontsize=8)
axes[0].set_title("Shortcut kapandı mı?", fontsize=10); axes[0].set_ylim(0, 28)
b3 = axes[1].bar(x, [g[k_]["dis_test_yanlis_yakalama"] for k_ in kl], 0.5, color=GRI)
iz_dis = json.load(open(f"{C}/deney3_sonuc.json"))["dis_test_iddia_kanit"]["yanlis_isaretleme_orani"]
b4 = axes[1].bar([3], [iz_dis], 0.5, color=VURGU); etiketle(axes[1], b3, "%{:.1f}"); etiketle(axes[1], b4, "%{:.1f}")
axes[1].set_xticks(range(4), adlar + ["İzan\n(kanıtı okur)"], fontsize=8.5); axes[1].set_ylabel("Yakalanan yanlış iddia (%)")
axes[1].set_title("Ama hiç görülmemiş bültenlerde başarı artmadı", fontsize=10); axes[1].set_ylim(0, 105)
for a in axes: a.yaxis.grid(True, color="#eeeeee"); a.set_axisbelow(True)
kaydet(fig, "ek_kisayol_kapatma")

# ---------------- Zaman kaymasi ----------------
d3 = json.load(open(f"{C}/deney3_sonuc.json"))
fig, ax = plt.subplots(figsize=(6.4, 3.4)); x = np.arange(2)
b1 = ax.bar(x - 0.18, [d3["zaman_sadece_iddia"]["rastgele_ayrim_macroF1"], d3["zaman_iddia_kanit"]["rastgele_ayrim_macroF1"]], 0.36, color=GRI, label="Rastgele bölme")
b2 = ax.bar(x + 0.18, [d3["zaman_sadece_iddia"]["zamana_gore_macroF1"], d3["zaman_iddia_kanit"]["zamana_gore_macroF1"]], 0.36, color=VURGU, label="Eski → yeni (zamana göre)")
etiketle(ax, b1, "{:.3f}"); etiketle(ax, b2, "{:.3f}")
ax.set_xticks(x, ["Kara kutu (sadece iddia)", "İzan (iddia + kanıt)"]); ax.set_ylabel("Makro F1"); ax.set_ylim(0, 0.7); ax.yaxis.set_major_formatter(virgul)
ax.legend(frameon=False, fontsize=8.5); ax.yaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True)
ax.set_title("Modeller zamanla eskiyor: arşiv güncel tutulmalı")
kaydet(fig, "ek_zaman")

# ---------------- BERTurk karsilastirmasi (Colab'da uretilen sonuc varsa) ----------------
yol = f"{C}/berturk_sonuc.json"
if os.path.exists(yol):
    bt = json.load(open(yol)); d1 = json.load(open(f"{C}/deney1_sonuc.json"))
    adlar = ["Kara kutu\n(TF-IDF, sadece iddia)", "BERTurk\n(sadece iddia)", "BERTurk\n(iddia + kanıt)"]
    pl = [d1["platform_degisimi_karar_degisim_orani"], bt["berturk_sadece_iddia"]["platform_degisim_orani"], bt["berturk_iddia_kanit"]["platform_degisim_orani"]]
    rs = [d1["rastgele_degisim_karar_degisim_orani"], bt["berturk_sadece_iddia"]["rastgele_degisim_orani"], bt["berturk_iddia_kanit"]["rastgele_degisim_orani"]]
    fig, ax = plt.subplots(figsize=(7, 3.5)); x = np.arange(3)
    b1 = ax.bar(x - 0.18, pl, 0.36, color=VURGU, label="Platform adı değişince"); b2 = ax.bar(x + 0.18, rs, 0.36, color=GRI, label="Rastgele kelime değişince")
    etiketle(ax, b1, "%{:.1f}"); etiketle(ax, b2, "%{:.1f}")
    ax.set_xticks(x, adlar, fontsize=8.5); ax.set_ylabel("Kararın değiştiği deneme (%)"); ax.legend(frameon=False, fontsize=8.5)
    ax.yaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True); ax.set_title("Büyük dil modeli de kopya çekiyor mu?")
    kaydet(fig, "ek_berturk")
else:
    print("   (berturk_sonuc.json yok: BERTurk sekli Colab'da 12_berturk.py calistiktan sonra uretilecek)")

# ---------------- Saglamlik kontrolleri (16 ve 17 numarali dosyalar) ----------------
if os.path.exists(f"{C}/saglamlik_kontrolleri.json") and os.path.exists(f"{C}/once_gerekce_sonuc.json"):
    sk = json.load(open(f"{C}/saglamlik_kontrolleri.json")); og = json.load(open(f"{C}/once_gerekce_sonuc.json"))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    s1 = sk["S1_sizinti"]
    b = axes[0].bar(["Tüm bülten\n(n=%d)" % s1["dis_test_n"], "Eğitime benzeyenler\nçıkarılınca (n=%d)" % s1["temiz_n"]], [s1["izan_tum"], s1["izan_temiz"]], color=[GRI, VURGU], width=0.5)
    etiketle(axes[0], b, "%{:.1f}"); axes[0].set_ylim(0, 105); axes[0].set_title("Veri sızıntısı yok", fontsize=10); axes[0].set_ylabel("Yakalanan yanlış iddia (%)")
    s2 = sk["S2_hukum_kaliplari"]
    b = axes[1].bar(["Normal kanıt", "Hüküm kalıpları\nsilinmiş kanıt"], [s2["bulten_yakalama_normal"], s2["bulten_yakalama_hukumsuz"]], color=[GRI, VURGU], width=0.5)
    etiketle(axes[1], b, "%{:.1f}"); axes[1].set_ylim(0, 105); axes[1].set_title("\"Doğru değildir\" ezberi değil", fontsize=10)
    s3 = sk["S3_kapsayicilik"]
    b = axes[2].bar(["Standart XAI\ncümlesi", "İzan\ngerekçesi", "Rastgele\ncümle"],
                    [100 * s3["standart_xai_ortalama_olasilik_dususu"], 100 * s3["izan_ortalama_olasilik_dususu"], 100 * s3["rastgele_ortalama_olasilik_dususu"]], color=[GRI, VURGU, GRI], width=0.5)
    etiketle(axes[2], b, "{:.2f}"); axes[2].set_title("Cümle çıkarılınca güven düşüşü", fontsize=10); axes[2].set_ylabel("Olasılık düşüşü (yüzde puan)")
    for a in axes: a.yaxis.grid(True, color="#eeeeee"); a.set_axisbelow(True); a.tick_params(axis="x", labelsize=8.5)
    kaydet(fig, "ek_saglamlik")
    fig, ax = plt.subplots(figsize=(7.2, 3.4)); ad3 = ["Kara kutu\n(sadece iddia)", "İzan\n(tüm kanıt)", "İzan\n(önce gerekçe, sonra karar)"]
    kl3 = ["kara_kutu_sadece_iddia", "izan_tum_kanit", "izan_once_gerekce_sonra_karar"]; x = np.arange(3)
    b1 = ax.bar(x - 0.18, [100 * og[k]["macroF1"] for k in kl3], 0.36, color=VURGU, label="Makro F1 (×100)")
    b2 = ax.bar(x + 0.18, [og[k]["yanlis_alarm_dogru_iddialarda"] for k in kl3], 0.36, color=GRI, label="Doğru iddiaya \"yanlış\" deme (%)")
    etiketle(ax, b1, "{:.1f}"); etiketle(ax, b2, "%{:.1f}")
    ax.set_xticks(x, ad3, fontsize=8.5); ax.set_ylim(0, 100); ax.legend(frameon=False, fontsize=8.5); ax.yaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True)
    ax.set_title(f"Başarı ve yanlış alarm (FCTR test, doğru iddia n = {og['test_dogru_iddia_sayisi']})")
    kaydet(fig, "ek_yanlis_alarm")
