Web Sitesi Ziyaret Tahmini (Website_Traffic_Forecasting)
Zafer Acar'ın Yapay Zeka Kampı ödevi, Zafer hocanın yöntemiyle yeniden çözüm.

Dosyalar:
  Website_Traffic_Forecasting.ipynb: adım adım anlatımlı defter (çıktılarıyla birlikte)
  website_traffic.csv: veri
  models/website_traffic_model.joblib: kaydedilmiş model
  requirements.txt

Çalıştırma: pip install -r requirements.txt ardından jupyter notebook Website_Traffic_Forecasting.ipynb (hücreleri baştan sona çalıştırın). Defter veri dosyasını ve models klasörünü kendi klasöründe arar.

Model joblib ile bir sözlük olarak kaydedildi. Anahtarlar: sonuc (statsmodels SARIMAX sonuç nesnesi), model_adi, son_tarih. Yükleme: paket = joblib.load("models/website_traffic_model.joblib"), tahmin için paket["sonuc"].get_forecast(28).summary_frame().

Veri kaynağı: https://thecleverprogrammer.com/2022/06/28/website-traffic-forecasting-using-python/ (veri GitHub amankharwal/Website-data kopyasından)

Hazırlayan: Dr. Gülçin Itırlı Aslan
