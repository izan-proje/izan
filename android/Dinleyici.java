package org.izan.uyari;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.content.Context;
import android.content.Intent;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Parcelable;
import android.provider.Telephony;
import android.service.notification.NotificationListenerService;
import android.service.notification.StatusBarNotification;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * AMAÇ: Mesaj uygulamalarının bildirimlerini kendiliğinden okur; tuzak görürse sesli bir uyarı bildirimi gösterir.
 * Kullanıcının bir şey sorması ya da açması gerekmez. Mesajlar saklanmaz ve telefondan çıkmaz (INTERNET izni yoktur).
 */
public class Dinleyici extends NotificationListenerService {
    static final Set<String> UYGULAMALAR = new HashSet<>(Arrays.asList(
        "com.whatsapp", "com.whatsapp.w4b", "org.telegram.messenger", "org.telegram.messenger.web", "com.instagram.android",
        "com.facebook.orca", "com.facebook.katana", "com.zhiliaoapp.musically", "com.ss.android.ugc.trill", "org.thoughtcrime.securesms",
        "com.google.android.apps.messaging", "com.samsung.android.messaging", "com.android.mms"));
    static final String KANAL = "tuzak";
    // Aynı mesaj için iki kez uyarmamak üzere son uyarıların özeti (yalnızca bellekte)
    private final Map<Integer, Boolean> uyarilan = new LinkedHashMap<Integer, Boolean>() {
        @Override protected boolean removeEldestEntry(Map.Entry<Integer, Boolean> e) { return size() > 200; }
    };

    @Override public void onNotificationPosted(StatusBarNotification s) {
        if (s == null || s.getPackageName().equals(getPackageName())) return;
        String sms = Telephony.Sms.getDefaultSmsPackage(this);
        if (!UYGULAMALAR.contains(s.getPackageName()) && !s.getPackageName().equals(sms)) return;
        incele(this, s.getPackageName(), s.getNotification());
    }

    void incele(Context c, String paket, Notification n) {
        Bundle e = n.extras;
        if (e == null || (n.flags & Notification.FLAG_GROUP_SUMMARY) != 0) return;
        CharSequence kim = e.getCharSequence(Notification.EXTRA_TITLE);
        List<String> l = mesajlar(e);
        // Dolandırıcı mesajı parça parça yazabilir: önce son mesaj, sonra son üç mesaj birlikte
        for (int i = l.size() - 1; i >= 0; i--) if (bak(c, paket, kim, l.get(i), l.get(i))) return;
        if (l.size() > 1) {
            String son = l.get(l.size() - 1);
            bak(c, paket, kim, String.join(". ", l.subList(Math.max(0, l.size() - 3), l.size())), son);
        }
    }

    private boolean bak(Context c, String paket, CharSequence kim, String metin, String anahtar) {
        Tuzak t = Tuzak.bul(metin);
        if (t == null) return false;
        if (uyarilan.put((paket + "|" + kim + "|" + anahtar).hashCode(), true) == null) uyar(c, kim == null ? "" : kim.toString(), t);
        return true;
    }

    /** Bildirimdeki, kullanıcının kendisinin yazmadığı mesajlar (eskiden yeniye). */
    static List<String> mesajlar(Bundle e) {
        List<String> l = new ArrayList<>();
        Parcelable[] p = e.getParcelableArray(Notification.EXTRA_MESSAGES);
        if (p != null) {
            for (Parcelable x : p) if (x instanceof Bundle) {
                Bundle b = (Bundle) x; CharSequence y = b.getCharSequence("text");
                boolean kendi = b.getCharSequence("sender") == null && b.get("sender_person") == null;
                if (y != null && !kendi) l.add(y.toString());
            }
            if (p.length > 0) return l;
        }
        CharSequence[] s = e.getCharSequenceArray(Notification.EXTRA_TEXT_LINES);
        if (s != null) for (CharSequence y : s) if (y != null) l.add(y.toString());
        CharSequence u = e.getCharSequence(Notification.EXTRA_BIG_TEXT);
        if (u == null) u = e.getCharSequence(Notification.EXTRA_TEXT);
        if (u != null && l.isEmpty()) l.add(u.toString());
        return l;
    }

    static void uyar(Context c, String kim, Tuzak t) {
        NotificationManager m = c.getSystemService(NotificationManager.class);
        Notification.Builder b;
        if (Build.VERSION.SDK_INT >= 26) {
            NotificationChannel k = new NotificationChannel(KANAL, "Tuzak uyarıları", NotificationManager.IMPORTANCE_HIGH);
            k.enableVibration(true); m.createNotificationChannel(k); b = new Notification.Builder(c, KANAL);
        } else b = new Notification.Builder(c).setPriority(Notification.PRIORITY_MAX).setDefaults(Notification.DEFAULT_ALL);
        int no = (kim + t.tur).hashCode();
        Intent ac = new Intent(c, UyariSayfasi.class).putExtra("kim", kim).putExtra("etiket", t.etiket).putExtra("baslik", t.baslik)
            .putExtra("neden", t.neden).putExtra("yap", t.yap).setFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
        int d = PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE;
        String yazi = (kim.isEmpty() ? "" : "Gönderen: " + kim + "\n") + t.baslik + " " + t.yap;
        b.setSmallIcon(R.drawable.uyari).setColor(0xFF6C1D8F).setContentTitle(t.etiket).setContentText(t.baslik)
            .setStyle(new Notification.BigTextStyle().bigText(yazi)).setAutoCancel(true)
            .setContentIntent(PendingIntent.getActivity(c, no, ac, d))
            .addAction(new Notification.Action.Builder(null, "Telefonla ara",
                PendingIntent.getActivity(c, 1, new Intent(Intent.ACTION_DIAL, Uri.parse("tel:")), d)).build());
        m.notify(no, b.build());
        android.content.SharedPreferences sp = c.getSharedPreferences("izan", MODE_PRIVATE);   // yalnızca uyarı sayısı tutulur
        sp.edit().putInt("uyari", sp.getInt("uyari", 0) + 1).apply();
    }
}
