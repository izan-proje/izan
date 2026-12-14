"""
22_google_form_olustur.py  -  ANKETIN GOOGLE FORMLAR SURUMUNU URETEN BETIK
==========================================================================
Bu betik, cikti/anket_maddeleri.json dosyasindaki 12 iddiadan bir Google Apps
Script kodu (rapor/Izan_Google_Form.gs) uretir. O kod script.google.com'da bir
kez calistirildiginda, kagit anketle BIREBIR AYNI sorulari iceren Google Formu
sizin hesabinizda kendiliginden olusturur.

Formun yapisi (bolumler):
  0) Katilim kosullari   -> kosulu saglamayan "Tesekkurler" bolumune gider
  1) Tanisma sorulari + ZARF KODU (A/B/C) + baslama saati
  A) 12 iddia, yalnizca iddia
  B) 12 iddia + Izan'in karari
  C) 12 iddia + Izan'in karari + gerekcesi
  D) Anket sonu bilgilendirme + 12 iddianin dogru cevabi + veri kullanim izni
  X) Kosulu saglamayanlar icin tesekkur sayfasi
Rastgele atama: Katilimci kapali zarftan cikan karttaki kodu secer.
"""
import json, os
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = json.load(open(f"{KOK}/cikti/anket_maddeleri.json", encoding="utf-8"))

def temiz(iddia):
    for son in [" iddiası", " İddiası"]:
        if iddia.endswith(son): iddia = iddia[: -len(son)]
    return iddia.replace("\xa0", " ")

YONERGE = {
    "A": "Aşağıdaki 12 iddiayı sosyal medyada gördüğünüzü düşünün. Her iddia için doğru mu, yanlış mı olduğunu düşündüğünüzü ve ne kadar emin olduğunuzu işaretleyin. Lütfen internetten arama yapmayın.",
    "B": "Aşağıdaki 12 iddiayı sosyal medyada gördüğünüzü düşünün. Her iddianın altında, İzan adlı yapay zekâ aracının o iddia hakkındaki kararı yazmaktadır. Yapay zekâ araçları yanılabilir. Her iddia için kendi kararınızı ve ne kadar emin olduğunuzu işaretleyin. Lütfen internetten arama yapmayın.",
    "C": "Aşağıdaki 12 iddiayı sosyal medyada gördüğünüzü düşünün. Her iddianın altında, İzan adlı yapay zekâ aracının kararı ve bu kararın gerekçesi olarak kanıttan seçtiği cümle yazmaktadır. Yapay zekâ araçları yanılabilir. Her iddia için kendi kararınızı ve ne kadar emin olduğunuzu işaretleyin. Lütfen internetten arama yapmayın.",
}
maddeler = []
for m in M:
    karar = "YANLIŞ" if m["izan_gosterilen_etiket"] == "Yanlış" else "DOĞRU"
    maddeler.append({"no": m["no"], "iddia": temiz(m["iddia"]),
                     "B": f"İzan'ın kararı: {karar}",
                     "C": f"İzan'ın kararı: {karar}\nİzan'ın gerekçesi: “{m['izan_gerekcesi'].replace(chr(160), ' ')}”"})
manipule = [m for m in M if m["manipule"]]
bilgi = ("Katılımınız için teşekkür ederiz. Bu çalışmada, yapay zekâ destekli bir aracın gösterdiği bilgilerin insanların kararlarını nasıl etkilediğini inceledik. "
         "Katılımcılar üç gruba ayrıldı: bir grup yalnızca iddiaları gördü, bir grup yapay zekânın kararını da gördü, bir grup ise kararın yanında yapay zekânın gerekçesini de gördü.\n\n"
         "Kararı gösterilen gruplarda, yapay zekânın kararlarından üçü bilerek yanlış verilmiştir:\n" +
         "\n".join(f"• \"{temiz(m['iddia'])}\" iddiası aslında {'YANLIŞTIR' if m['gercek_etiket'] == 'Yanlış' else 'DOĞRUDUR'}." for m in manipule) +
         "\n\nAmacımız, insanların yapay zekânın kararını sorgulayıp sorgulamadığını ölçmekti. Bunu fark etmemiş olmanız son derece olağandır; araştırmalar insanların yapay zekâya kolayca güvendiğini göstermektedir.\n\n"
         "Buradan çıkarılacak ders: Bir yapay zekâ aracı \"doğru\" ya da \"yanlış\" dediğinde kararı değil, gerekçeyi okuyun ve mümkünse güvenilir bir kaynaktan doğrulayın.")
cevaplar = "\n".join(f"{m['no']}. {temiz(m['iddia'])} → {'YANLIŞ' if m['gercek_etiket'] == 'Yanlış' else 'DOĞRU'}" for m in M)

veri = {"maddeler": maddeler, "yonerge": YONERGE, "bilgi": bilgi, "cevaplar": cevaplar}
JS = r"""// IZAN - SOSYAL MEDYADAKI IDDIALAR ANKETI (Google Formlar) - kod/22_google_form_olustur.py ile uretildi
// KULLANIM: Kod.gs icindeki HER SEYI silin, bu kodun tamamini yapistirin, Kaydet, izanAnketiniOlustur secili iken Calistir.
var VERI = __VERI__;

function izanAnketiniOlustur() {
  Logger.log('1/6 Form oluşturuluyor...');
  var form = FormApp.create('Sosyal Medyadaki İddialar Anketi');
  form.setDescription('Bu anket, TÜBİTAK 2204-A Lise Öğrencileri Araştırma Projeleri Yarışması kapsamında lise öğrencilerince yürütülen bir araştırmanın parçasıdır ve okul etik kurulunca onaylanmıştır.\n\n' +
    'Amaç: İnsanların sosyal medyadaki iddiaları nasıl değerlendirdiğini ve yapay zekâ destekli bir aracın bu değerlendirmeye etkisini incelemek. Araştırmanın amacının tam ölçülebilmesi için bazı ayrıntılar anketin sonunda size açıklanacaktır.\n\n' +
    'Süre: Yaklaşık 10–15 dakika.\n' +
    'Gizlilik: Adınız, e-posta adresiniz veya kimliğinizi belirleyecek hiçbir bilgi istenmez. Yanıtlar yalnızca bu araştırmada, toplu olarak kullanılır.\n' +
    'Gönüllülük: Katılım tamamen gönüllüdür. İstediğiniz an sayfayı kapatarak ayrılabilirsiniz; gönderilmeyen yanıtlar kaydedilmez. Anketin sonunda yanıtlarınızın kullanılmasına izin vermemeyi de seçebilirsiniz.');
  // Ayarlar: bazi hesap turlerinde bazilari desteklenmez; hata verirse atlanir ve gunluge yazilir
  dene_('E-posta toplamayı kapatma', function () { form.setCollectEmail(false); });
  dene_('İlerleme çubuğu', function () { form.setProgressBar(true); });
  dene_('Soru sırasını sabitleme', function () { form.setShuffleQuestions(false); });
  dene_('Yanıt düzenlemeyi kapatma', function () { form.setAllowResponseEdits(false); });
  dene_('Sonuç özetini gizleme', function () { form.setPublishingSummary(false); });
  dene_('Başka yanıt gönder bağlantısı', function () { form.setShowLinkToRespondAgain(true); });
  dene_('Teşekkür mesajı', function () { form.setConfirmationMessage('Katılımınız için teşekkür ederiz. Unutmayın: Bir yapay zekâ aracı "doğru" ya da "yanlış" dediğinde kararı değil, gerekçeyi okuyun ve güvenilir bir kaynaktan doğrulayın.'); });
  Logger.log('2/6 Katılım koşulları ve tanışma soruları ekleniyor...');

  // ---- 0) Katılım koşulları
  var kosul = form.addMultipleChoiceItem().setTitle('Katılım koşulları').setRequired(true)
    .setHelpText('Bu ankete yalnızca 18 yaşından büyük olan, Millî Eğitim Bakanlığına bağlı herhangi bir okul veya kurumun öğrencisi, öğretmeni, yöneticisi veya personeli OLMAYAN ve gönüllü katılım formunu imzalamış kişiler katılabilir.');

  // ---- 1) Tanışma ve zarf kodu
  var p1 = form.addPageBreakItem().setTitle('Önce sizi biraz tanıyalım');
  form.addMultipleChoiceItem().setTitle('Yaşınız').setRequired(true).setChoiceValues(['18–24', '25–34', '35–44', '45–54', '55–64', '65 ve üzeri']);
  form.addMultipleChoiceItem().setTitle('Sosyal medyayı ne sıklıkla kullanırsınız?').setRequired(true).setChoiceValues(['Her gün', 'Haftada birkaç kez', 'Daha seyrek', 'Kullanmam']);
  form.addMultipleChoiceItem().setTitle('Haberleri çoğunlukla nereden öğrenirsiniz?').setRequired(true).setChoiceValues(['Sosyal medya', 'Televizyon', 'Haber siteleri', 'Çevremden', 'Diğer']);
  form.addMultipleChoiceItem().setTitle('Daha önce bir yapay zekâ aracı (ör. sohbet robotu) kullandınız mı?').setRequired(true).setChoiceValues(['Evet', 'Hayır']);
  form.addTimeItem().setTitle('Başlama saati').setHelpText('Telefonunuzdaki şu anki saati girin.').setRequired(true);
  var grup = form.addMultipleChoiceItem().setTitle('Kartınızda yazan grup kodu').setRequired(true)
    .setHelpText('Lütfen kartta yazan harfi seçin. Kendiniz bir harf seçmeyin.');

  Logger.log('3/6 A, B ve C bölümleri ekleniyor...');
  // ---- A, B, C) Anket bölümleri
  var sayfalar = {};
  ['A', 'B', 'C'].forEach(function (h) {
    sayfalar[h] = form.addPageBreakItem().setTitle('Sosyal medyadaki iddialar').setHelpText(VERI.yonerge[h]);
    VERI.maddeler.forEach(function (m) {
      var soru = form.addMultipleChoiceItem().setTitle(m.no + '. ' + m.iddia).setRequired(true)
        .setChoiceValues(['Doğru', 'Yanlış', 'Emin değilim']);
      if (h !== 'A') soru.setHelpText(m[h]);
      form.addScaleItem().setTitle('Ne kadar eminsiniz?').setBounds(1, 5)
        .setLabels('Hiç emin değilim', 'Çok eminim').setRequired(true);
    });
  });

  Logger.log('4/6 Bilgilendirme bölümü ekleniyor...');
  // ---- D) Bilgilendirme
  var pD = form.addPageBreakItem().setTitle('Anket sonu bilgilendirme').setHelpText(VERI.bilgi);
  form.addSectionHeaderItem().setTitle('Ankette gördüğünüz bütün iddiaların doğru cevapları').setHelpText(VERI.cevaplar);
  form.addTimeItem().setTitle('Bitiş saati').setHelpText('Telefonunuzdaki şu anki saati girin.').setRequired(true);
  form.addMultipleChoiceItem().setTitle('Bu açıklamayı okuduktan sonra yanıtlarımın araştırmada kullanılmasına').setRequired(true)
    .setChoiceValues(['İzin veriyorum', 'İzin vermiyorum (yanıtlarım silinecek)']);

  // ---- X) Koşulu sağlamayanlar
  var pX = form.addPageBreakItem().setTitle('Teşekkür ederiz')
    .setHelpText('Bu araştırmaya katılım koşullarını sağlamadığınız için anket burada sona eriyor. İlginiz için teşekkür ederiz. Lütfen "Gönder" düğmesine basın.');

  Logger.log('5/6 Bölümler arası geçişler ayarlanıyor...');
  // ---- Bölümler arası geçişler
  kosul.setChoices([
    kosul.createChoice('Evet: 18 yaşından büyüğüm, MEB\'e bağlı bir okul veya kurumun öğrencisi, öğretmeni, yöneticisi veya personeli değilim gönüllü katılım formunu imzaladım ve bu araştırmaya gönüllü olarak katılıyorum.', FormApp.PageNavigationType.CONTINUE),
    kosul.createChoice('Hayır, bu koşullardan en az birini sağlamıyorum.', pX)
  ]);
  grup.setChoices([grup.createChoice('A', sayfalar.A), grup.createChoice('B', sayfalar.B), grup.createChoice('C', sayfalar.C)]);
  sayfalar.B.setGoToPage(pD);                              // A bölümü bitince → bilgilendirme
  sayfalar.C.setGoToPage(pD);                              // B bölümü bitince → bilgilendirme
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
os.makedirs(f"{KOK}/rapor", exist_ok=True)
kod = JS.replace("__VERI__", json.dumps(veri, ensure_ascii=False, indent=1))
open(f"{KOK}/rapor/Izan_Google_Form.gs", "w", encoding="utf-8").write(kod)
open(f"{KOK}/rapor/Izan_Google_Form.txt", "w", encoding="utf-8").write(kod)
print("yazildi:", len(kod), "karakter")
print(bilgi[:600])
