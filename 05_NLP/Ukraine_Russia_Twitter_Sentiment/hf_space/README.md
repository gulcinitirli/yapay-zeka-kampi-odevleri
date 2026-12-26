---
title: Ukrayna Rusya Tweet Duygu Analizi
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.50.0
app_file: app.py
python_version: "3.10"
pinned: false
---

# Ukrayna Rusya Tweet Duygu Analizi

Zafer Acar'ın Yapay Zeka Kampı ödevi kapsamında Ukrayna Rusya tweet duygu analizi (Ukraine vs Russia Twitter Sentiment Analysis) projesi.

Dosyalar: `app.py` (Streamlit uygulaması), `Ukraine_Russia_Twitter_Sentiment.ipynb` (adım adım anlatımlı defter), `ukraine_russia_tweets.csv` (veri), `models/` (kaydedilmiş model), `requirements.txt`. Defterin kullandığı nltk_data klasörü de pakette.

Yerelde çalıştırma: `pip install -r requirements.txt` ardından `streamlit run app.py`. Defteri çalıştırmak için `requirements.txt` yerine notebook paketindeki requirements dosyasını kullanın (matplotlib, seaborn, wordcloud ve jupyter gerekir); defter veri dosyasını ve `models` klasörünü kendi klasöründe arar.

Hazırlayan: Dr. Gülçin Itırlı Aslan
