Spam Yorum Tespiti (Spam_Comments_Detection)
Zafer Acar'ın Yapay Zeka Kampı ödevi, Zafer hocanın yöntemiyle yeniden çözüm.

Dosyalar:
  Spam_Comments_Detection.ipynb: adım adım anlatımlı defter (çıktılarıyla birlikte)
  youtube_spam_comments.csv: veri
  models/spam_comment_model.joblib: kaydedilmiş model
  requirements.txt

Çalıştırma: pip install -r requirements.txt ardından jupyter notebook Spam_Comments_Detection.ipynb (hücreleri baştan sona çalıştırın). Defter veri dosyasını ve models klasörünü kendi klasöründe arar.

Model joblib ile bir sözlük olarak kaydedildi. Anahtarlar: model (TF IDF ve sınıflandırıcıyı içeren tek pipeline, ham metin alır), model_adi, siniflar. Yükleme: paket = joblib.load("models/spam_comment_model.joblib"), tahmin için paket["model"].predict(["metin"]).

Veri kaynağı: https://archive.ics.uci.edu/static/public/380/youtube+spam+collection.zip

Hazırlayan: Dr. Gülçin Itırlı Aslan
