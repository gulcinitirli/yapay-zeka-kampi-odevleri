Kullanıcı Segmentasyonu (User_Profiling_Segmentation)
Zafer Acar'ın Yapay Zeka Kampı ödevi, Zafer hocanın yöntemiyle yeniden çözüm.

Dosyalar:
  User_Profiling_Segmentation.ipynb: adım adım anlatımlı defter (çıktılarıyla birlikte)
  user_profiles_for_ads.csv: veri
  models/user_profiling_model.joblib
  requirements.txt

Çalıştırma: pip install -r requirements.txt ardından jupyter notebook User_Profiling_Segmentation.ipynb (hücreleri baştan sona çalıştırın). Defter veri dosyasını ve models klasörünü kendi klasöründe arar.

Modeller joblib ile bir sözlük olarak kaydedildi. Anahtarlar: model (eğitilmiş pipeline, predict ile küme numarası verir), ozellikler (model girdi sütunları, sırasıyla), model_adi, kume_adlari (küme numarasından ada), kume_profili (her kümenin profil tablosu), girdi_ozeti (her girdi sütununun en küçük, ortanca ve en büyük değeri). Yükleme: paket = joblib.load("models/<dosya>.joblib"), küme için paket["model"].predict(X[paket["ozellikler"]]).

Veri kaynağı: https://amanxai.com/wp-content/uploads/2024/02/user_profiles-1.zip

Hazırlayan: Dr. Gülçin Itırlı Aslan
