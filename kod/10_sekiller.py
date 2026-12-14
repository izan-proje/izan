"""10_sekiller.py - Rapordaki grafikleri deney sonuc dosyalarindan cizer (elle sayi girilmez)."""
import os, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = f"{KOK}/cikti"; S = f"{C}/sekiller"; os.makedirs(S, exist_ok=True)
VURGU, GRI, YAZI = "#2a6fdb", "#80868b", "#333333"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#bbbbbb", "axes.labelcolor": YAZI, "xtick.color": YAZI, "ytick.color": YAZI})

def cubuk(ad, etiketler, degerler, renkler, ybaslik, baslik, bicim="{:.1f}", ymax=None):
    fig, ax = plt.subplots(figsize=(6.2, 3.2), dpi=300)
    b = ax.bar(etiketler, degerler, color=renkler, width=0.55, edgecolor="white", linewidth=2)
    for r, v in zip(b, degerler):
        ax.text(r.get_x() + r.get_width() / 2, v, bicim.format(v).replace(".", ","), ha="center", va="bottom", fontsize=9, color=YAZI)
    ax.set_ylabel(ybaslik); ax.set_title(baslik, fontsize=10, color=YAZI, loc="left")
    ax.yaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True)
    if ymax: ax.set_ylim(0, ymax)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))
    fig.tight_layout(); fig.savefig(f"{S}/{ad}.png"); plt.close(fig)

d1 = json.load(open(f"{C}/deney1_sonuc.json"))
cubuk("sekil1_kisayol", ["Rastgele bir kelime\ndeğiştirildiğinde", "Sadece platform adı\ndeğiştirildiğinde"],
      [d1["rastgele_degisim_karar_degisim_orani"], d1["platform_degisimi_karar_degisim_orani"]], [GRI, VURGU],
      "Kararın değiştiği durum (%)", "Kara kutu modelin kararı ne sıklıkla değişiyor?", "%{:.1f}", 20)

d2 = json.load(open(f"{C}/deney2b_sonuc.json"))["skor_duzeltici"]["ortalama"]
cubuk("sekil2_gerekce", ["İlk\ncümle", "Son\ncümle", "Standart\nXAI", "Rastgele\ncümle", "İzan"],
      [d2["ilk"], d2["son"], d2["standart_xai"], d2["rastgele"], d2["izan"]], [GRI, GRI, GRI, GRI, VURGU],
      "Uzmanın düzeltici bilgisiyle\nörtüşme (F1)", "Seçilen gerekçe uzmanın gerekçesine ne kadar benziyor?", "{:.3f}", 0.2)

d3 = json.load(open(f"{C}/deney3_sonuc.json"))
cubuk("sekil3_dis_test", ["Sadece iddiayı okuyan\n(kara kutu)", "İddia + kanıtı okuyan\n(İzan)"],
      [d3["dis_test_sadece_iddia"]["yanlis_isaretleme_orani"], d3["dis_test_iddia_kanit"]["yanlis_isaretleme_orani"]], [GRI, VURGU],
      "Yanlış olarak yakalanan (%)", f"Hiç görülmemiş resmi bültenlerdeki {d3['dis_test_iddia_kanit']['n']} yanlış iddia", "%{:.1f}", 105)
print(sorted(os.listdir(S)))
