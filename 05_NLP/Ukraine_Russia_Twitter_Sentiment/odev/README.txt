Ukrayna Rusya Tweet Duygu Analizi (Ukraine_Russia_Twitter_Sentiment)
Zafer Acar'ın Yapay Zeka Kampı ödevi, Zafer hocanın yöntemiyle yeniden çözüm.

Dosyalar:
  Ukraine_Russia_Twitter_Sentiment.ipynb: adım adım anlatımlı defter (çıktılarıyla birlikte)
  ukraine_russia_tweets.csv: veri
  models/tweet_sentiment_model.joblib: kaydedilmiş model
  nltk_data: defterin kullandığı NLTK verisi (stopwords ve vader_lexicon), defter bu klasörü kendi klasöründe arar
  requirements.txt

Çalıştırma: pip install -r requirements.txt ardından jupyter notebook Ukraine_Russia_Twitter_Sentiment.ipynb (hücreleri baştan sona çalıştırın). Defter veri dosyasını ve models klasörünü kendi klasöründe arar.

Model joblib ile bir sözlük olarak kaydedildi. Anahtarlar: model (TF IDF ve sınıflandırıcıyı içeren tek pipeline, ham metin alır), model_adi, siniflar. Yükleme: paket = joblib.load("models/tweet_sentiment_model.joblib"), tahmin için paket["model"].predict(["metin"]). Metin önce küçük harfe çevrilmelidir.

Veri kaynağı: https://www.kaggle.com/datasets/towhidultonmoy/russia-vs-ukraine-tweets-datasetdaily-updated

Hazırlayan: Dr. Gülçin Itırlı Aslan
