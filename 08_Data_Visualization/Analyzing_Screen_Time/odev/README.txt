Ekran Süresi Analizi (Analyzing_Screen_Time)
Zafer Acar'ın Yapay Zeka Kampı ödevi, Zafer hocanın yöntemiyle yeniden çözüm.

Dosyalar:
  Analyzing_Screen_Time.ipynb: adım adım anlatımlı defter (çıktılarıyla birlikte)
  veri: screentime_analysis.csv
  models/screen_ozet.joblib
  requirements.txt

Çalıştırma: pip install -r requirements.txt ardından jupyter notebook Analyzing_Screen_Time.ipynb (hücreleri baştan sona çalıştırın). Defter dosyaları kendi klasöründe arar.

Model notu: Bu konuda model eğitilmedi. models/screen_ozet.joblib bir sözlüktür: veri (temiz tablo), uygulama (uygulama özeti), katsayi (regresyon katsayıları ve p değerleri), r_kare (üç modelin R kare değeri).

Veri notu: Veri tek kullanıcının Ağustos 2024 kaydıdır, 200 satırdır ve aynı gün aynı uygulama için tekrar eden 64 satır içerir.

Veri kaynağı: https://amanxai.com/2024/09/16/analyzing-screen-time-with-python/ (screentime_analysis.csv, GitHub üzerindeki kopyası)

Hazırlayan: Dr. Gülçin Itırlı Aslan
