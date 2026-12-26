---
title: Online Ödeme Dolandırıcılığı Tespiti
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.40.0
app_file: app.py
python_version: "3.10"
pinned: false
---

# Online Ödeme Dolandırıcılığı Tespiti

Zafer Acar'ın Yapay Zeka Kampı ödevi kapsamında Online ödeme dolandırıcılığı tespiti (Online Payments Fraud Detection) projesi.

Dosyalar: `app.py` (Streamlit uygulaması), `Online_Payments_Fraud_Detection.ipynb` (adım adım anlatımlı defter), `paysim_ornek.csv` (veri), `models/` (kaydedilmiş modeller), `requirements.txt`.

Yerelde çalıştırma: `pip install -r requirements.txt` ardından `streamlit run app.py`. Defteri çalıştırmak için ek olarak `matplotlib`, `seaborn` ve `jupyter` kurun; defter veri dosyasını ve `models` klasörünü kendi klasöründe arar.

Tam PaySim verisi (yaklaşık 493 MB) pakete konmadı. Kaynağı: https://huggingface.co/datasets/theman10/paysim/resolve/main/paysim.csv . `tam_veri_kontrol.py` bu dosyayı `paysim.csv` adıyla aynı klasöre koyunca linkteki çözümü tam veride çalıştırır, sonucu `tam_veri_kontrol.log` içinde.

Hazırlayan: Dr. Gülçin Itırlı Aslan
