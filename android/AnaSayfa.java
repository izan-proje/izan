package org.izan.uyari;

import android.app.Activity;
import android.content.ComponentName;
import android.content.Intent;
import android.net.Uri;
import android.os.Build;
import android.provider.Settings;

/** Kurulum sayfası: bir kez izin verilir, sonra İzan kendiliğinden çalışır. */
public class AnaSayfa extends Activity {
    private boolean acik() {
        String s = Settings.Secure.getString(getContentResolver(), "enabled_notification_listeners");
        return s != null && s.contains(new ComponentName(this, Dinleyici.class).flattenToString());
    }
    @Override protected void onResume() {
        super.onResume();
        if (Build.VERSION.SDK_INT >= 33 && checkSelfPermission("android.permission.POST_NOTIFICATIONS") != 0 && !sorduk) {
            sorduk = true; requestPermissions(new String[]{"android.permission.POST_NOTIFICATIONS"}, 1);
        }
        ciz();
    }
    private boolean sorduk;
    private void ciz() {
        Gorunum g = new Gorunum(this); boolean a = acik();
        g.yazi("İzan", 30, true, 0xFF1F2937);
        g.kutu(a ? "✓ İzan açık. Mesajlarınızı tuzaklara karşı izliyor." : "İzan henüz kapalı. Aşağıdaki düğmeyle açın.", 20, a ? 0xFFDCF3E4 : 0xFFFDF2E0, a ? 0xFF14532D : 0xFF5B3A06);
        g.yazi("Size para, kod ya da şifre isteyen bir mesaj gelirse İzan kendiliğinden uyarır. Bir şey sormanız gerekmez.", 19, false, 0xFF1F2937);
        if (!a) {
            g.yazi("İzin vermeden önce bilin: İzan, WhatsApp, Telegram, Instagram, Messenger, TikTok ve SMS bildirimlerindeki yazıyı okur. Mesajları saklamaz. İnternet izni yoktur; mesajlar telefonunuzdan çıkamaz.", 17, false, 0xFF374151);
            g.dugme("Kabul ediyorum, İzan'ı aç", 0xFF1D4ED8, 0xFFFFFFFF, v -> startActivity(new Intent(Settings.ACTION_NOTIFICATION_LISTENER_SETTINGS)));
            g.yazi("Açılan listede İzan'ı bulup açın. “Kısıtlanmış ayar” yazarsa aşağıdaki düğmeye basın, sağ üstteki üç noktadan “Kısıtlanmış ayarlara izin ver”i seçip yeniden deneyin.", 16, false, 0xFF6B7280);
            g.dugme("İzan'ın uygulama ayarları", 0xFFEEF2FF, 0xFF1D4ED8, v -> startActivity(new Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.parse("package:" + getPackageName()))));
        } else {
            g.yazi("Bugüne kadar uyarı sayısı: " + getSharedPreferences("izan", MODE_PRIVATE).getInt("uyari", 0), 17, false, 0xFF6B7280);
            g.dugme("İzni yönet ya da kapat", 0xFFF3F4F6, 0xFF1F2937, v -> startActivity(new Intent(Settings.ACTION_NOTIFICATION_LISTENER_SETTINGS)));
        }
        g.dugme("Deneme uyarısı göster", 0xFFEEF2FF, 0xFF1D4ED8, v -> Dinleyici.uyar(this, "Deneme", Tuzak.bul("Acil para lazım, bu ibana gönderir misin")));
        g.yazi("Hesabım ya da telefonum çalındıysa", 21, true, 0xFF1F2937);
        g.yazi("1. Bankanızı kartın arkasındaki numaradan arayın, hesapları kapattırın.\n2. Telefon elinizde değilse hattınızı kapattırın.\n3. Yakınlarınıza başka bir telefondan haber verin.\n4. Güvenli bir cihazdan önce e-posta, sonra diğer şifreleri değiştirin.\n5. Mesajları silmeden polise ya da savcılığa başvurun.", 17, false, 0xFF1F2937);
        g.dugme("Yakınlarıma uyarı mesajı gönder", 0xFF1E8449, 0xFFFFFFFF, v -> startActivity(Intent.createChooser(new Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_TEXT,
            "Merhaba, hesabım çalındı. Hesabımdan gelen mesajlara inanmayın, para ve kod göndermeyin, bağlantılara tıklamayın. Beni telefonla arayıp sesimi duymadan işlem yapmayın."), "Uyarı gönder")));
    }
}
