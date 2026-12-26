---
title: Evcil Hayvan Görüntü Bölütleme
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.50.0
app_file: app.py
python_version: "3.10"
pinned: false
---

# Evcil Hayvan Görüntü Bölütleme

Zafer Acar'ın Yapay Zeka Kampı ödevi kapsamında Oxford-IIIT Pet verisinde görüntü bölütleme (Image Segmentation) projesi.

Dosyalar: `app.py` (Streamlit uygulaması), `Image_Segmentation.ipynb` (adım adım anlatımlı defter), `models/` (kaydedilmiş modeller), `ornek_gorseller/` (uygulamada denemek için örnekler), `requirements.txt`.

Yerelde çalıştırma: `pip install -r requirements.txt` ardından `streamlit run app.py`. Oxford-IIIT Pet verisi (yaklaşık 792 MB) pakete konmadı. Defterin veri indirme hücreleri verileri robots.ox.ac.uk adresinden indirir, veri klasörü adı veri olmalıdır.

Hazırlayan: Dr. Gülçin Itırlı Aslan
