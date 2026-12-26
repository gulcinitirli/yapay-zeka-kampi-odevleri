Yemek teslimat süresi tahmini

Dosyalar:
Food_Delivery_Time_Prediction.ipynb : adım adım anlatımlı, çıktıları kayıtlı defter
deliverytime_full.csv : veri dosyası (defterle aynı klasörde durmalı)
models/food_delivery_model.joblib : kaydedilmiş model (joblib)
requirements.txt : gerekli kütüphaneler

Çalıştırma: tüm dosyaları aynı klasöre çıkarın, pip install -r requirements.txt yapın ve defteri Jupyter ile açın.
Modeli kullanma: joblib.load("models/food_delivery_model.joblib") bir sözlük döndürür; "model" anahtarı eğitilmiş modeli, "ozellikler" anahtarı modelin beklediği sütunları verir.

Hazırlayan: Dr. Gülçin Itırlı Aslan
