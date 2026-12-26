Garson bahşişi tahmini

Dosyalar:
Waiter_Tips_Prediction.ipynb : adım adım anlatımlı, çıktıları kayıtlı defter
tips.csv : veri dosyası (defterle aynı klasörde durmalı)
models/waiter_tips_model.joblib : kaydedilmiş model (joblib)
requirements.txt : gerekli kütüphaneler

Çalıştırma: tüm dosyaları aynı klasöre çıkarın, pip install -r requirements.txt yapın ve defteri Jupyter ile açın.
Modeli kullanma: joblib.load("models/waiter_tips_model.joblib") bir sözlük döndürür; "model" anahtarı eğitilmiş modeli, "ozellikler" anahtarı modelin beklediği sütunları verir.

Hazırlayan: Dr. Gülçin Itırlı Aslan
