Kredi Kartı Müşteri Kümeleme (Credit_Card_Clustering)
Zafer Acar'ın Yapay Zeka Kampı ödevi, Zafer hocanın yöntemiyle yeniden çözüm.

Dosyalar:
  Credit_Card_Clustering.ipynb: adım adım anlatımlı defter (çıktılarıyla birlikte)
  cc_general.csv: veri
  models/credit_card_clustering_model.joblib
  requirements.txt

Çalıştırma: pip install -r requirements.txt ardından jupyter notebook Credit_Card_Clustering.ipynb (hücreleri baştan sona çalıştırın). Defter veri dosyasını ve models klasörünü kendi klasöründe arar.

Modeller joblib ile bir sözlük olarak kaydedildi. Anahtarlar: model (eğitilmiş pipeline, predict ile küme numarası verir), ozellikler (model girdi sütunları, sırasıyla), model_adi, kume_adlari (küme numarasından ada), kume_profili (her kümenin profil tablosu), girdi_ozeti (her girdi sütununun en küçük, ortanca ve en büyük değeri). Yükleme: paket = joblib.load("models/<dosya>.joblib"), küme için paket["model"].predict(X[paket["ozellikler"]]).

Veri kaynağı: https://raw.githubusercontent.com/RAHULKASHYAP02/Credit-Card-Segmentation/master/CC%20GENERAL.csv (özgün kaynak: https://statso.io/customer-segmentation-case-study/)

Hazırlayan: Dr. Gülçin Itırlı Aslan
