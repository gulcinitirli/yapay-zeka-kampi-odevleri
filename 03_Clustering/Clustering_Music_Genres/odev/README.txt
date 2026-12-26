Şarkı Kümeleme (Clustering_Music_Genres)
Zafer Acar'ın Yapay Zeka Kampı ödevi, Zafer hocanın yöntemiyle yeniden çözüm.

Dosyalar:
  Clustering_Music_Genres.ipynb: adım adım anlatımlı defter (çıktılarıyla birlikte)
  Spotify-2000.csv: veri
  models/music_genres_clustering_model.joblib
  requirements.txt

Çalıştırma: pip install -r requirements.txt ardından jupyter notebook Clustering_Music_Genres.ipynb (hücreleri baştan sona çalıştırın). Defter veri dosyasını ve models klasörünü kendi klasöründe arar.

Modeller joblib ile bir sözlük olarak kaydedildi. Anahtarlar: model (eğitilmiş pipeline, predict ile küme numarası verir), ozellikler (model girdi sütunları, sırasıyla), model_adi, kume_adlari (küme numarasından ada), kume_profili (her kümenin profil tablosu), girdi_ozeti (her girdi sütununun en küçük, ortanca ve en büyük değeri), sarkilar ve sarki_matrisi (şarkı listesi ve ölçekli ses matrisi, en yakın şarkıyı bulmak için). Yükleme: paket = joblib.load("models/<dosya>.joblib"), küme için paket["model"].predict(X[paket["ozellikler"]]).

Veri kaynağı: https://github.com/hannahlevin/spotify-2000 (Kaggle: iamsumat/spotify-top-2000s-mega-dataset)

Hazırlayan: Dr. Gülçin Itırlı Aslan
