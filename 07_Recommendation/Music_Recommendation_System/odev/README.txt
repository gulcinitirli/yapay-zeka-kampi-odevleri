Müzik Öneri Sistemi (Music_Recommendation_System)
Zafer Acar'ın Yapay Zeka Kampı ödevi, Zafer hocanın yöntemiyle yeniden çözüm.

Dosyalar:
  Music_Recommendation_System.ipynb: adım adım anlatımlı defter (çıktılarıyla birlikte)
  veri: Spotify-2000.csv
  models/music_model.joblib
  requirements.txt

Çalıştırma: pip install -r requirements.txt ardından jupyter notebook Music_Recommendation_System.ipynb (hücreleri baştan sona çalıştırın). Defter dosyaları kendi klasöründe arar.

Model notu: Model joblib ile bir sözlük olarak kaydedildi. Anahtarlar: sarkilar (şarkı tablosu), ozellikler (9 özellik adı), ortalama, std, Zn (1994x9 standartlaştırılmış ve L2 normlu özellikler), alpha. Yükleme: paket = joblib.load("models/music_model.joblib").

Veri notu: Spotify API ve çalma listesi kullanılmadı, veri Spotify-2000.csv dosyasıdır.

Veri kaynağı: https://amanxai.com/2023/07/31/music-recommendation-system-using-python/ (Spotify-2000.csv; Spotify API anahtarı kullanılmadı)

Hazırlayan: Dr. Gülçin Itırlı Aslan
