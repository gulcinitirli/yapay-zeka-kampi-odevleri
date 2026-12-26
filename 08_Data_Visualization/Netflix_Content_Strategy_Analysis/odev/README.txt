Netflix İçerik Stratejisi Analizi (Netflix_Content_Strategy_Analysis)
Zafer Acar'ın Yapay Zeka Kampı ödevi, Zafer hocanın yöntemiyle yeniden çözüm.

Dosyalar:
  Netflix_Content_Strategy_Analysis.ipynb: adım adım anlatımlı defter (çıktılarıyla birlikte)
  veri: netflix_content.csv
  models/netflix_ozet.joblib
  requirements.txt

Çalıştırma: pip install -r requirements.txt ardından jupyter notebook Netflix_Content_Strategy_Analysis.ipynb (hücreleri baştan sona çalıştırın). Defter dosyaları kendi klasöründe arar.

Model notu: Bu konuda model eğitilmedi. models/netflix_ozet.joblib bir sözlüktür: veri (temiz tablo, 24.812 satır, Donem sütunlu) ve tekil (başlık bazlı tablo, 19.158 satır).

Veri notu: Veri iki altı aylık listenin birleşimidir. Dönem ayrımı satır sırasından çıkarılmıştır, dosyada dönem sütunu yoktur.

Veri kaynağı: https://amanxai.com/2024/09/30/netflix-content-strategy-analysis-with-python/ (netflix_content.csv, makale sayfasındaki veri)

Hazırlayan: Dr. Gülçin Itırlı Aslan
