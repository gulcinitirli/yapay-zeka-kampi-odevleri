Netflix Abone Sayısı Tahmini (Netflix_Subscriptions_Forecasting)
Zafer Acar'ın Yapay Zeka Kampı ödevi, Zafer hocanın yöntemiyle yeniden çözüm.

Dosyalar:
  Netflix_Subscriptions_Forecasting.ipynb: adım adım anlatımlı defter (çıktılarıyla birlikte)
  netflix_subscriptions.csv: veri
  models/netflix_arima_model.joblib: kaydedilmiş model
  requirements.txt

Çalıştırma: pip install -r requirements.txt ardından jupyter notebook Netflix_Subscriptions_Forecasting.ipynb (hücreleri baştan sona çalıştırın). Defter veri dosyasını ve models klasörünü kendi klasöründe arar.

Model joblib ile bir sözlük olarak kaydedildi. Anahtarlar: sonuc (statsmodels ARIMA sonuç nesnesi), model_adi, son_tarih, birim (milyon). Yükleme: paket = joblib.load("models/netflix_arima_model.joblib"), tahmin için paket["sonuc"].get_forecast(8).summary_frame().

Veri kaynağı: https://amanxai.com/2023/08/07/netflix-subscriptions-forecasting-using-python/

Hazırlayan: Dr. Gülçin Itırlı Aslan
