Online Ödeme Dolandırıcılığı Tespiti (Online_Payments_Fraud_Detection)
Zafer Acar'ın Yapay Zeka Kampı ödevi, Zafer hocanın yöntemiyle yeniden çözüm.

Dosyalar:
  Online_Payments_Fraud_Detection.ipynb: adım adım anlatımlı defter (çıktılarıyla birlikte)
  paysim_ornek.csv: veri
  models/fraud_detection_model.joblib
  tam_veri_kontrol.py ve tam_veri_kontrol.log: linkteki çözümün tam PaySim verisinde çalıştırılması (tam veri pakette yok, kaynağı aşağıda)
  requirements.txt

Çalıştırma: pip install -r requirements.txt ardından jupyter notebook Online_Payments_Fraud_Detection.ipynb (hücreleri baştan sona çalıştırın). Defter veri dosyasını ve models klasörünü kendi klasöründe arar.

Modeller joblib ile bir sözlük olarak kaydedildi. Anahtarlar: model (eğitilmiş pipeline), ozellikler (model girdi sütunları, sırasıyla), model_adi, esik. Yükleme: paket = joblib.load("models/<dosya>.joblib"), tahmin için paket["model"].predict(X[paket["ozellikler"]]).

Veri kaynağı: https://huggingface.co/datasets/theman10/paysim/resolve/main/paysim.csv

Hazırlayan: Dr. Gülçin Itırlı Aslan
