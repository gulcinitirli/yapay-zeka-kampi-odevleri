Uygulama Yorumu Duygu Analizi (App_Reviews_Sentiment_Analysis)
Zafer Acar'ın Yapay Zeka Kampı ödevi, Zafer hocanın yöntemiyle yeniden çözüm.

Dosyalar:
  App_Reviews_Sentiment_Analysis.ipynb: adım adım anlatımlı defter (çıktılarıyla birlikte)
  telegram_reviews.csv: veri
  models/app_review_model.joblib: kaydedilmiş model
  requirements.txt

Çalıştırma: pip install -r requirements.txt ardından jupyter notebook App_Reviews_Sentiment_Analysis.ipynb (hücreleri baştan sona çalıştırın). Defter veri dosyasını ve models klasörünü kendi klasöründe arar.

Model joblib ile bir sözlük olarak kaydedildi. Anahtarlar: model (TF IDF ve sınıflandırıcıyı içeren tek pipeline, ham metin alır), model_adi, siniflar. Yükleme: paket = joblib.load("models/app_review_model.joblib"), tahmin için paket["model"].predict(["metin"]). Metin önce küçük harfe çevrilmelidir.

Veri kaynağı: https://huggingface.co/datasets/sealuzh/app_reviews (Telegram yorumları)

Hazırlayan: Dr. Gülçin Itırlı Aslan
