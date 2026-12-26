Kredi Skoru Sınıflandırma (Credit_Score_Classification)
Zafer Acar'ın Yapay Zeka Kampı ödevi, Zafer hocanın yöntemiyle yeniden çözüm.

Dosyalar:
  Credit_Score_Classification.ipynb: adım adım anlatımlı defter (çıktılarıyla birlikte)
  credit_score_ham.csv: veri
  models/credit_score_model.joblib
  requirements.txt

Çalıştırma: pip install -r requirements.txt ardından jupyter notebook Credit_Score_Classification.ipynb (hücreleri baştan sona çalıştırın). Defter veri dosyasını ve models klasörünü kendi klasöründe arar.

Modeller joblib ile bir sözlük olarak kaydedildi. Anahtarlar: model (eğitilmiş pipeline), ozellikler (model girdi sütunları, sırasıyla), model_adi, siniflar. Yükleme: paket = joblib.load("models/<dosya>.joblib"), tahmin için paket["model"].predict(X[paket["ozellikler"]]).

Veri kaynağı: https://huggingface.co/datasets/Davichick/Credit-score-analysis/resolve/main/Credit_Score.csv

Hazırlayan: Dr. Gülçin Itırlı Aslan
