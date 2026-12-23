package org.izan.uyari;

import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** Mesajda para, kod, şifre tuzağı var mı? eklenti/tuzak.js ile aynı sonucu verir (test: TuzakTest). */
final class Tuzak {
    final String tur, etiket, baslik, neden, yap;

    private Tuzak(String tur, String ekNeden) {
        String[] t = null;
        for (String[] x : Kurallar.TUR) if (x[0].equals(tur)) t = x;
        this.tur = tur; etiket = t[1]; baslik = t[2]; neden = ekNeden + t[3]; yap = t[4];
    }

    static String sade(String s) {
        s = s.replace('İ', 'i').replace('I', 'i').toLowerCase(Locale.ROOT);
        String a = "çğıöşüâîû", b = "cgiosuaiu";
        StringBuilder o = new StringBuilder();
        for (char c : s.toCharArray()) { int i = a.indexOf(c); o.append(i < 0 ? c : b.charAt(i)); }
        return o.toString().replaceAll("[\\s\\u00a0]+", " ").trim();
    }

    private static boolean var(Pattern p, String m) { return p.matcher(m).find(); }

    static String alanAdi(String adres) {
        Matcher m = Pattern.compile("^(?:https?://)?(?:[^/@\\s]*@)?([^/\\s:?#]+)").matcher(adres.toLowerCase(Locale.ROOT));
        return m.find() ? m.group(1).replaceFirst("^www\\.", "").replaceFirst("\\.+$", "") : "";
    }

    /** null: sorun yok. "": şüpheli adres. Dolu: taklit edilen kurumun gerçek adresi. */
    static String sahteAdres(String adres) {
        String a = alanAdi(adres);
        if (a.isEmpty() || a.matches("(.*\\.)?(gov|edu)\\.tr")) return null;
        for (String[] k : Kurallar.KURUM)
            for (int i = 1; i < k.length; i++) if (a.equals(k[i]) || a.endsWith("." + k[i])) return null;
        for (String[] k : Kurallar.KURUM) {
            boolean es = k[0].length() <= 4 ? Pattern.compile("(?:^|[.-])" + Pattern.quote(k[0]) + "(?:[.-]|$)").matcher(a).find() : a.contains(k[0]);
            if (es) return k[1];
        }
        return a.matches("\\d{1,3}(\\.\\d{1,3}){3}") || a.matches("(.*\\.)?xn--.*") ? "" : null;
    }

    static Tuzak bul(String metin) {
        String m = sade(metin);
        if (m.length() < 8) return null;
        if (var(Kurallar.KOD, m) && var(Kurallar.KOD_ISTEK, m) && !var(Kurallar.KOD_IYI, m)) return new Tuzak("kod", "");
        if (var(Kurallar.UZAKTAN, m)) return new Tuzak("uzaktan", "");
        boolean baglanti = false;
        Matcher b = Kurallar.BAGLANTI.matcher(metin);
        while (b.find()) {
            baglanti = true;
            String g = sahteAdres(b.group());
            if (g != null) return new Tuzak("baglanti", g.isEmpty() ? "" : "Bağlantının adresi \"" + alanAdi(b.group()) + "\". Bu, gerçek adres olan " + g + " değil. ");
        }
        if (baglanti && var(Kurallar.YEM, m)) return new Tuzak("baglanti", "");
        if (var(Kurallar.KISA_NUMARA, m) && Pattern.compile("\\byaz").matcher(m).find()) return null;
        boolean kisa = m.length() <= 500;
        if (kisa && var(Kurallar.YATIRIM, m)) return new Tuzak("yatirim", "");
        if (var(Kurallar.IBAN, m)) return new Tuzak("para", "");
        if (kisa && var(Kurallar.PARA, m) && var(Kurallar.ISTEK, m)
                && (Pattern.compile("\\biban|\\bborc\\b|\\bodunc").matcher(m).find() || var(Kurallar.BASKI, m))) return new Tuzak("para", "");
        return null;
    }
}
