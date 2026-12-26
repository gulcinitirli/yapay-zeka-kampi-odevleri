Kredi Onayı Tahmini (Loan_Approval_Prediction)
Zafer Acar'ın Yapay Zeka Kampı ödevi, Zafer hocanın yöntemiyle yeniden çözüm.

Dosyalar:
  Loan_Approval_Prediction.ipynb: adım adım anlatımlı defter (çıktılarıyla birlikte)
  loan_prediction.csv: veri
  models/loan_approval_model.joblib
  models/loan_approval_full_model.joblib
  requirements.txt

Çalıştırma: pip install -r requirements.txt ardından jupyter notebook Loan_Approval_Prediction.ipynb (hücreleri baştan sona çalıştırın). Defter veri dosyasını ve models klasörünü kendi klasöründe arar.

Modeller joblib ile bir sözlük olarak kaydedildi. Anahtarlar: model (eğitilmiş pipeline), ozellikler (model girdi sütunları, sırasıyla), model_adi. Yükleme: paket = joblib.load("models/<dosya>.joblib"), tahmin için paket["model"].predict(X[paket["ozellikler"]]).

Veri kaynağı: https://huggingface.co/datasets/Ravichandrachilde/loan-prediction-dataset/resolve/main/train.csv

Hazırlayan: Dr. Gülçin Itırlı Aslan
