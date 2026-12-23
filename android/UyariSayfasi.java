package org.izan.uyari;

import android.app.Activity;
import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.speech.tts.TextToSpeech;
import java.util.Locale;

/** Uyarı bildirimine dokununca açılan büyük yazılı sayfa; uyarıyı sesli de okur. */
public class UyariSayfasi extends Activity {
    private TextToSpeech ses;
    @Override protected void onCreate(Bundle b) { super.onCreate(b); ciz(getIntent()); }
    @Override protected void onNewIntent(Intent i) { super.onNewIntent(i); setIntent(i); ciz(i); }
    private String al(Intent i, String a) { String s = i.getStringExtra(a); return s == null ? "" : s; }
    private void ciz(Intent i) {
        Gorunum g = new Gorunum(this); String kim = al(i, "kim"), okunacak = "Dikkat. " + al(i, "baslik") + " " + al(i, "yap");
        g.kutu(al(i, "etiket"), 28, 0xFF6C1D8F, 0xFFFFFFFF);
        if (!kim.isEmpty()) g.yazi("Gönderen: " + kim, 18, false, 0xFF4B5563);
        g.yazi(al(i, "baslik"), 24, true, 0xFF1F2937);
        g.kutu(al(i, "yap"), 21, 0xFFF3E8FA, 0xFF3B0F4F);
        g.yazi(al(i, "neden"), 18, false, 0xFF1F2937);
        g.dugme("Telefonla ara", 0xFF1D4ED8, 0xFFFFFFFF, v -> startActivity(new Intent(Intent.ACTION_DIAL, Uri.parse("tel:"))));
        g.dugme("Sesli oku", 0xFFEEF2FF, 0xFF1D4ED8, v -> oku(okunacak));
        g.dugme("Tamam", 0xFFF3F4F6, 0xFF1F2937, v -> finish());
        g.yazi("İzan mesajı gerçekten kimin yazdığını bilemez; yanılabilir. Kararı siz verirsiniz.", 15, false, 0xFF6B7280);
    }
    private void oku(String s) {
        if (ses != null) { ses.speak(s, TextToSpeech.QUEUE_FLUSH, null, "izan"); return; }
        ses = new TextToSpeech(this, d -> { if (d == TextToSpeech.SUCCESS) { ses.setLanguage(new Locale("tr", "TR")); ses.setSpeechRate(0.9f); ses.speak(s, TextToSpeech.QUEUE_FLUSH, null, "izan"); } });
    }
    @Override protected void onDestroy() { if (ses != null) ses.shutdown(); super.onDestroy(); }
}
