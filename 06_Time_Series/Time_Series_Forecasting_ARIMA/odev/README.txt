Google Hisse Fiyatı Tahmini (ARIMA) (Time_Series_Forecasting_ARIMA)
Zafer Acar'ın Yapay Zeka Kampı ödevi, Zafer hocanın yöntemiyle yeniden çözüm.

Dosyalar:
  Time_Series_Forecasting_ARIMA.ipynb: adım adım anlatımlı defter (çıktılarıyla birlikte)
  goog_yf.csv: veri
  models/google_arima_model.joblib: kaydedilmiş model
  requirements.txt

Çalıştırma: pip install -r requirements.txt ardından jupyter notebook Time_Series_Forecasting_ARIMA.ipynb (hücreleri baştan sona çalıştırın). Defter veri dosyasını ve models klasörünü kendi klasöründe arar.

Model joblib ile bir sözlük olarak kaydedildi. Anahtarlar: sonuc (statsmodels ARIMA sonuç nesnesi), model_adi, son_tarih, carpan (fiyat çarpanı 20), son_fiyat. Yükleme: paket = joblib.load("models/google_arima_model.joblib"), tahmin için paket["sonuc"].get_forecast(10).summary_frame().

Veri kaynağı: https://thecleverprogrammer.com/2022/06/21/time-series-forecasting-with-arima/ (veri yfinance ile yeniden indirildi)

Hazırlayan: Dr. Gülçin Itırlı Aslan
