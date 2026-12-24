"""
dil_araclari.py: Türkçe dil modelini (BERTurk) eğiten ve kullanan fonksiyonlar

Tek başına çalıştırılmaz; dil_modeli.py ve ozet_deneyi.py bu fonksiyonları kullanır.
"""
import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from araclar import SINIFLAR, TOHUM, VERI

BERTURK = VERI + "/hazir_modeller/dbmdz__bert-base-turkish-cased"          # projenin veri klasörüne kaydedilmiş hazır Türkçe model
if not os.path.exists(BERTURK):
    BERTURK = "dbmdz/bert-base-turkish-cased"                            # kayıtlı değilse internetten açılır
CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"                   # ekran kartı varsa onu kullan
ayirici = AutoTokenizer.from_pretrained(BERTURK)                         # metni modelin anladığı parçalara böler


def okunacak_metin(tablo, ozet_goster=True):
    """Modelin okuduğu metin: iddia + özet + doğrulama yazısının sonu (sonuç çoğunlukla sonda yazılır)."""
    ozet = tablo["summary"].fillna("").astype(str) if ozet_goster and "summary" in tablo else ""
    return (tablo["claim"].astype(str) + " " + ayirici.sep_token + " " + ozet + " " + tablo["evidence"].fillna("").astype(str).str[-1500:]).tolist()


def sayilara_cevir(metinler):
    """Metinleri modelin okuyacağı sayılara çevirir (en çok 512 parça)."""
    x = ayirici(metinler, truncation=True, max_length=512, padding="max_length", return_tensors="pt")
    return x["input_ids"], x["attention_mask"]


def egit(tablo, gizleme=0.0):
    """
    Hazır BERTurk modelini doğrulanmış iddialarla dört tur eğitir.
    gizleme: özetin gizlenme olasılığı (0: hep görünür, 0.5: yarı yarıya, 1: hiç görünmez).
    """
    torch.manual_seed(TOHUM)                                             # her çalıştırmada aynı başlangıç
    model = AutoModelForSequenceClassification.from_pretrained(BERTURK, num_labels=3).to(CIHAZ)
    y = torch.tensor([SINIFLAR.index(k) for k in tablo["kategori"]])     # kararları 0, 1, 2 sayılarına çevir
    agirlik = (len(y) / (3 * torch.bincount(y, minlength=3).float())).to(CIHAZ)              # az görülen sınıfın hatası daha çok sayılır
    ozetli, ozetsiz = sayilara_cevir(okunacak_metin(tablo)), sayilara_cevir(okunacak_metin(tablo, ozet_goster=False))
    zar = torch.Generator().manual_seed(TOHUM + 1)                       # hangi iddiada özetin gizleneceğini seçer
    gruplar = DataLoader(list(zip(*ozetli, *ozetsiz, y)), batch_size=16, shuffle=True,
                         generator=torch.Generator().manual_seed(TOHUM))  # veriyi 16'lı gruplarla ver
    ogrenme = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)              # modelin ağırlıklarını düzelten yöntem
    adim = len(gruplar) * 4
    hiz = get_linear_schedule_with_warmup(ogrenme, int(0.1 * adim), adim)                    # öğrenme hızı önce artar, sonra azalır
    hata_olcusu = torch.nn.CrossEntropyLoss(weight=agirlik)              # tahminin gerçek karardan ne kadar uzak olduğu
    olcek = torch.amp.GradScaler(enabled=CIHAZ == "cuda")                # yarım duyarlıklı sayılarla hızlı eğitim için
    model.train()
    for tur in range(4):
        for kimlik, maske, kimlik2, maske2, hedef in gruplar:
            gizle = (torch.rand(len(hedef), generator=zar) < gizleme)[:, None]               # her turda yeniden seçilir
            kimlik, maske = torch.where(gizle, kimlik2, kimlik), torch.where(gizle, maske2, maske)
            ogrenme.zero_grad()                                          # önceki adımın düzeltmesini sıfırla
            with torch.autocast(CIHAZ, dtype=torch.float16, enabled=CIHAZ == "cuda"):
                hata = hata_olcusu(model(input_ids=kimlik.to(CIHAZ), attention_mask=maske.to(CIHAZ)).logits, hedef.to(CIHAZ))
            olcek.scale(hata).backward()                                 # hatanın nereden geldiğini hesapla
            olcek.unscale_(ogrenme)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)      # aşırı büyük düzeltmeleri sınırla
            olcek.step(ogrenme); olcek.update(); hiz.step()              # modeli düzelt
        print("Tur", tur + 1, "bitti")
    return model.eval()


@torch.no_grad()                                                         # tahmin yaparken öğrenme kapalıdır
def olasilik(model, tablo, ozet_goster=True):
    """Her iddia için üç kararın olasılığı."""
    metinler, sonuc = okunacak_metin(tablo, ozet_goster), []
    for i in range(0, len(metinler), 16):
        x = ayirici(metinler[i:i + 16], truncation=True, max_length=512, padding=True, return_tensors="pt").to(CIHAZ)
        sonuc.append(torch.softmax(model(**x).logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(sonuc)
