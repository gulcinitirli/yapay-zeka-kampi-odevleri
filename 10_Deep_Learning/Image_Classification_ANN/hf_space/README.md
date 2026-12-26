---
title: Fashion MNIST Yapay Sinir Ağı ile Görsel Sınıflandırma
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.50.0
app_file: app.py
python_version: "3.10"
pinned: false
---

# Fashion MNIST Yapay Sinir Ağı ile Görsel Sınıflandırma

Zafer Acar'ın Yapay Zeka Kampı ödevi kapsamında yapay sinir ağı ile görsel sınıflandırma (Image Classification with ANN) projesi.

Dosyalar: `app.py` (Streamlit uygulaması), `Image_Classification_ANN.ipynb` (adım adım anlatımlı defter), `models/` (kaydedilmiş modeller), ann_lib.py (yardımcı fonksiyonlar), `requirements.txt`.

Yerelde çalıştırma: `pip install -r requirements.txt` ardından `streamlit run app.py`. veri/ klasöründe Fashion MNIST dosyaları (fm_*.gz) bulunur, yoksa ann_lib.py internetten indirir.

Hazırlayan: Dr. Gülçin Itırlı Aslan
