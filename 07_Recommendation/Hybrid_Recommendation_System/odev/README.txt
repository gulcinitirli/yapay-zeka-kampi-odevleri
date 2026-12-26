Hibrit Moda Öneri Sistemi (Hybrid_Recommendation_System)
Zafer Acar'ın Yapay Zeka Kampı ödevi, Zafer hocanın yöntemiyle yeniden çözüm.

Dosyalar:
  Hybrid_Recommendation_System.ipynb: adım adım anlatımlı defter (çıktılarıyla birlikte)
  veri: fashion_products.csv
  models/hybrid_model.joblib
  requirements.txt

Çalıştırma: pip install -r requirements.txt ardından jupyter notebook Hybrid_Recommendation_System.ipynb (hücreleri baştan sona çalıştırın). Defter dosyaları kendi klasöründe arar.

Model notu: Model joblib ile bir sözlük olarak kaydedildi. Anahtarlar: urun (ürün tablosu), S (1000x1000 içerik benzerliği), P (100x1000 tahmin edilen puanlar), R (100x1000 kullanıcının puanladığı ürünler), alpha, tfidf (TF IDF dönüştürücü). Yükleme: paket = joblib.load("models/hybrid_model.joblib"). scikit learn sürümü 1.5.2 olmalıdır, tfidf nesnesi bu sürümle kaydedildi.

Veri notu: Veri sentetik görünür, her ürüne tek puan verilmiştir.

Veri kaynağı: https://amanxai.com/2023/06/05/hybrid-recommendation-system-using-python/ (fashion_products.csv, ödev sayfasındaki veri)

Hazırlayan: Dr. Gülçin Itırlı Aslan
