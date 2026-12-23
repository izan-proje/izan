"""
uygulama.py: İzan'ın tarayıcıda açılan deneme sayfası ve öğrenme modu

Öğrenme modunda önce yalnızca gerekçe gösterilir. Kullanıcı kendi kararını verir,
doğrulayıcının kararını sonra görür. Amaç, yapay zekaya körü körüne uymak değil düşünmektir.
"""
import gradio as gr
from sunucu import kontrol_et

YOK = "Arşivde benzer bir iddia bulunamadı. Bu, iddianın doğru olduğu anlamına gelmez; resmî kaynaklara bakın."


def gerekceyi_goster(iddia):
    """Kararı söylemeden eşleşen iddiayı ve gerekçeyi gösterir."""
    s = kontrol_et(iddia)
    if s["durum"] == "yok":
        return YOK, s
    return f"**Benzer iddia:** {s['eslesen_iddia']}\n\n**Gerekçe:** {s['gerekce']}\n\nSizce bu iddia doğru mu, yanlış mı?", s


def karari_goster(s, kullanici):
    """Kullanıcının kararını doğrulayıcının kararıyla karşılaştırır."""
    if not s or s["durum"] == "yok":
        return YOK
    ayni = "Kararınız doğrulayıcınınkiyle aynı." if kullanici == s["karar"] else "Kararınız doğrulayıcınınkinden farklı; gerekçeyi yeniden okuyun."
    return f"**Doğrulayıcının kararı: {s['karar']}**\n\n{ayni}\n\nKaynak: {s['kaynak']} {s['adres']}"


with gr.Blocks(title="İzan") as sayfa:
    gr.Markdown("# İzan\nBir iddia yazın, gerekçeyi okuyun, önce siz karar verin.")
    iddia = gr.Textbox(label="İddia", lines=3)                           # kullanıcının yazdığı iddia
    ara = gr.Button("Gerekçeyi göster")
    gerekce, sonuc = gr.Markdown(), gr.State()                           # sonuç ekranda görünmeden saklanır
    kullanici = gr.Radio(["Doğru", "Yanlış", "Belirsiz/Karışık"], label="Sizin kararınız")
    ac, karar = gr.Button("Doğrulayıcının kararını göster"), gr.Markdown()
    ara.click(gerekceyi_goster, iddia, [gerekce, sonuc])                 # birinci düğme
    ac.click(karari_goster, [sonuc, kullanici], karar)                   # ikinci düğme

if __name__ == "__main__":
    sayfa.launch()
