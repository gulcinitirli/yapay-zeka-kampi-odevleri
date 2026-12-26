---
title: Yüz Nirengi Noktası Tespiti
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.50.0
app_file: app.py
python_version: "3.10"
pinned: false
---

# Yüz Nirengi Noktası Tespiti

Zafer Acar'ın Yapay Zeka Kampı ödevi kapsamında Yüz nirengi noktası tespiti (Face Landmarks Detection) projesi.

Dosyalar: `app.py` (Streamlit uygulaması), `Face_Landmarks_Detection.ipynb` (adım adım anlatımlı defter), `models/` (kaydedilmiş modeller), `ornek_gorseller/` (uygulamada denemek için örnekler), `requirements.txt`.

Yerelde çalıştırma: `pip install -r requirements.txt` ardından `streamlit run app.py`. ibug 300-W görüntü dosyaları (yaklaşık 1,8 GB) pakete konmadı. Önceden hazırlanmış 96x96 kırpılmış veri landmarks_96.npz ve iki etiket dosyası (xml) defter paketindedir, bu üçü varken defter görüntü dosyalarını indirmez.

Hazırlayan: Dr. Gülçin Itırlı Aslan
