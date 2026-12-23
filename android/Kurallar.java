package org.izan.uyari;

import java.util.regex.Pattern;

/** OTOMATİK ÜRETİLDİ: eklenti/tuzak.js dosyasından (node android/kurallari_aktar.js). Elle değiştirmeyin. */
final class Kurallar {
    static final Pattern IBAN = Pattern.compile("\\btr ?\\d{2}(?: ?\\d){22}(?!\\d)");
    static final Pattern PARA = Pattern.compile("\\biban|\\bhavale|\\beft\\b|\\bborc\\b|\\bodunc|\\bpara(?:ya|yi|m|n)?\\b|\\d ?(?:bin ?)?(?:tl|lira)\\b|\\b\\d+ ?bin\\b|\\bbin lira");
    static final Pattern ISTEK = Pattern.compile("\\b(?:gonder|yolla|at|aktar|yatir|ver|cikar|yap|hallet)(?:i?r|a?r|ebilir|abilir|iver|ıver)? ?m[iu]s[iu]n|\\b(?:gonder|yolla|aktar|yatir)(?:sene|sana|in|iniz|ir|ebilir)?\\b|\\b(?:atsana|atabilir|verebilir|yapabilir|cikarabilir|gonderebilir|yollayabilir)|\\blazim\\b|\\bihtiyac|\\bsikisti|\\brica (?:et|ed)|\\bvar m[iu]\\b");
    static final Pattern BASKI = Pattern.compile("\\bacil|\\bhemen\\b|\\bsu an (?:ara|konus|musait)|\\b(?:arama|konusam|acam)(?:iyor|a|am)|\\btoplantida|\\blimit|\\bkart[iı]m (?:bloke|calis)|\\bmobil banka|\\buygulama(?:ya|m)? (?:gir|acil)|\\b(?:yarin|aksam|aksama|haftaya|gun icinde) (?:geri|iade|yatir|gonder|ver|at)|\\bkimseye (?:soyle|bahset)|\\byeni numaram|\\btelefonum (?:bozul|kiril|calin)|\\bistemezdim");
    static final Pattern KOD = Pattern.compile("\\b(?:dogrulama|onay|guvenlik|sms|whatsapp|(?:6|alti|4|dort) haneli) (?:kod|sifre)|\\bkod(?:u|unu)? (?:geldi|gelecek|geldiyse)|\\bgelen (?:kod|sifre)|\\bsifreni\\b|\\bkart(?:inin)? (?:numara|bilgi)|\\bcvv\\b");
    static final Pattern KOD_ISTEK = Pattern.compile("\\b(?:gonder|yolla|at|soyle|ilet|yaz|ver|paylas|oku)(?:r|ir|ar|er|sana|sene|in|iniz|yun|yunuz|iver|ebilir|abilir|eyebilir)?(?: ?m[iu]s[iu]n(?:iz)?)?\\b");
    static final Pattern KOD_IYI = Pattern.compile("paylasma|kimseyle|soylemeyin|vermeyin|gondermeyin|iletmeyin");
    static final Pattern UZAKTAN = Pattern.compile("\\bany ?desk|\\bteam ?viewer|\\brust ?desk|\\balpemix|\\bekran(?:ini|inizi)? (?:paylas|yansit)|\\buzaktan (?:erisim|baglan|destek)|\\.apk\\b|\\bapk\\b");
    static final Pattern YEM = Pattern.compile("\\bhesab(?:in|iniz)[a-z]* .{0,25}(?:kapat|askiya|silin|kisitla|durdur)|\\btelif|\\bmavi tik|\\bbana oy|\\boy ver(?:ir|sene|iver|ebilir)|\\b(?:seni|sizi|hakkinda|hakkinizda) .{0,25}(?:sikayet|paylasmis)|\\b(?:bu|bundaki|fotograftaki|videodaki|buradaki) sen mi|\\bkargo(?:n|nuz)[a-z]* .{0,40}(?:adres|teslim edileme|odeme|gumruk)|\\bhgs|\\bceza(?:niz|n)\\b|\\bicra(?:niz|lik oldun| takib| dosya)|\\bdogrula(?:mak|yin|)\\b");
    static final Pattern YATIRIM = Pattern.compile("\\b\\d+ ?(?:bin)? ?(?:tl|lira)? ?(?:koydum|yatirdim|attim|gonderdim).{0,40}\\b(?:aldim|kazandim|cektim)|\\bgaranti(?:li)? (?:kazanc|gelir)|\\bbenim gibi (?:yatirim|kazan)|\\b(?:gunluk|haftalik) .{0,20}(?:kazanc|kazandiri)");
    static final Pattern KISA_NUMARA = Pattern.compile("\\b\\d{4} ?'? ?(?:e|a|ye|ya|ne|na)\\b");
    static final Pattern BAGLANTI = Pattern.compile("(?:https?:\\/\\/|www\\.)[^\\s<>\"]+|\\b[a-z0-9-]+(?:\\.[a-z0-9-]+)*\\.(?:com|net|org|info|xyz|site|online|top|shop|club|live|link|click|app|ly|gl|cc|io|co|me)(?:\\.tr)?(?:\\/[^\\s<>\"]*)?", Pattern.CASE_INSENSITIVE);
    /** {taklit edilen ad, gerçek adresler...} */
    static final String[][] KURUM = {
        {"instagram", "instagram.com"},
        {"facebook", "facebook.com", "fb.com"},
        {"whatsapp", "whatsapp.com", "whatsapp.net"},
        {"telegram", "telegram.org"},
        {"tiktok", "tiktok.com"},
        {"netflix", "netflix.com"},
        {"paypal", "paypal.com"},
        {"edevlet", "turkiye.gov.tr"},
        {"e-devlet", "turkiye.gov.tr"},
        {"turkiyegov", "turkiye.gov.tr"},
        {"ptt", "ptt.gov.tr", "pttavm.com", "turkiye.gov.tr"},
        {"ziraat", "ziraatbank.com.tr", "ziraatkatilim.com.tr"},
        {"garantibbva", "garantibbva.com.tr", "garanti.com.tr"},
        {"isbank", "isbank.com.tr"},
        {"akbank", "akbank.com", "akbank.com.tr"},
        {"yapikredi", "yapikredi.com.tr"},
        {"vakifbank", "vakifbank.com.tr"},
        {"halkbank", "halkbank.com.tr"},
        {"denizbank", "denizbank.com"},
        {"enpara", "enpara.com"},
        {"papara", "papara.com"},
        {"trendyol", "trendyol.com"},
        {"hepsiburada", "hepsiburada.com"},
        {"sahibinden", "sahibinden.com"}
    };
    /** {tür, etiket, başlık, neden, yapılacak} */
    static final String[][] TUR = {
        {"para", "İzan: ÖNCE ARA", "Bu mesajda sizden para isteniyor.", "Çalınan hesaplardan arkadaşlara ve akrabalara bu tür mesajlar gönderiliyor. İzan mesajı gerçekten tanıdığınızın yazıp yazmadığını bilemez.", "Para göndermeden önce bu kişiyi telefonla arayıp sesini duyun. Aynı sohbetten sormayın; karşınızdaki dolandırıcı olabilir."},
        {"kod", "İzan: KODU VERME", "Bu mesajda sizden kod ya da şifre isteniyor.", "Telefonunuza gelen kodu öğrenen kişi hesabınızı ya da banka uygulamanızı ele geçirebilir.", "Kodu kimseye vermeyin; tanıdığınız istese de vermeyin. Banka ve kurumlar sizden kod istemez."},
        {"uzaktan", "İzan: KURMA", "Bu mesaj telefonunuza erişim sağlayan bir uygulamadan söz ediyor.", "Uzaktan erişim ve ekran paylaşma uygulamalarıyla dolandırıcı, telefonunuzdaki banka uygulamasını görüp kullanabilir.", "Uygulamayı kurmayın, ekranınızı paylaşmayın. Bankanızı kartınızın arkasındaki numaradan kendiniz arayın."},
        {"baglanti", "İzan: TIKLAMA", "Bu mesajdaki bağlantı şifrenizi çalmak için hazırlanmış olabilir.", "Sahte giriş sayfaları gerçeğine çok benzer; yazdığınız şifre dolandırıcıya gider.", "Bağlantıya tıklamayın. Hesabınızı uygulamadan ya da adresi kendiniz yazarak kontrol edin."},
        {"yatirim", "İzan: ÖNCE ARA", "Bu mesaj kısa sürede yüksek kazanç vaat ediyor.", "Çalınan hesaplardan \"ben kazandım, sen de kazan\" paylaşımları yapılıyor.", "Para göndermeyin. Paylaşan kişiyi telefonla arayıp hesabının çalınıp çalınmadığını sorun."}
    };
}
