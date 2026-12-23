package org.izan.uyari;

import android.app.Activity;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.view.View;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

/** Büyük yazılı, yaşlı dostu basit görünüm yardımcıları. */
final class Gorunum {
    final Activity a; final LinearLayout k;
    Gorunum(Activity a) {
        this.a = a; k = new LinearLayout(a); k.setOrientation(LinearLayout.VERTICAL); int p = dp(20); k.setPadding(p, dp(28), p, p);
        ScrollView s = new ScrollView(a); s.setBackgroundColor(Color.WHITE); s.setFitsSystemWindows(true); s.addView(k); a.setContentView(s);
    }
    int dp(int x) { return Math.round(x * a.getResources().getDisplayMetrics().density); }
    TextView yazi(String s, int boy, boolean kalin, int renk) {
        TextView t = new TextView(a); t.setText(s); t.setTextSize(boy); t.setTextColor(renk); t.setLineSpacing(0, 1.15f);
        if (kalin) t.setTypeface(Typeface.DEFAULT_BOLD); t.setPadding(0, dp(6), 0, dp(6)); k.addView(t); return t;
    }
    TextView kutu(String s, int boy, int zemin, int renk) {
        TextView t = yazi(s, boy, true, renk); GradientDrawable g = new GradientDrawable(); g.setColor(zemin); g.setCornerRadius(dp(10));
        t.setBackground(g); t.setPadding(dp(14), dp(12), dp(14), dp(12)); return t;
    }
    Button dugme(String s, int zemin, int renk, View.OnClickListener o) {
        Button b = new Button(a); b.setText(s); b.setAllCaps(false); b.setTextSize(18); b.setTextColor(renk); b.setOnClickListener(o);
        GradientDrawable g = new GradientDrawable(); g.setColor(zemin); g.setCornerRadius(dp(10)); b.setBackground(g); b.setStateListAnimator(null);
        LinearLayout.LayoutParams l = new LinearLayout.LayoutParams(-1, dp(56)); l.topMargin = dp(10); k.addView(b, l); return b;
    }
}
