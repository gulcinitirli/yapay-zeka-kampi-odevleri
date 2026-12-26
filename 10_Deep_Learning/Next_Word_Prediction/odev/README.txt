LSTM ile Sonraki Kelime Tahmini (Next_Word_Prediction)
Zafer Acar'ın Yapay Zeka Kampı ödevi, Zafer hocanın yöntemiyle yeniden çözüm.

Dosyalar:
  Next_Word_Prediction.ipynb: adım adım anlatımlı defter (çıktılarıyla birlikte)
  veri: nwp_lib.py (yardımcı fonksiyonlar), veri/ klasörü
  models/nwp_benim.pt
  models/nwp_gecmis_benim.csv
  models/nwp_gecmis_link.csv
  models/nwp_link.pt
  models/nwp_ornekler.csv
  models/nwp_sonuc.csv
  requirements.txt

Çalıştırma: pip install -r requirements.txt ardından jupyter notebook Next_Word_Prediction.ipynb (hücreleri baştan sona çalıştırın). Defter dosyaları kendi klasöründe arar.

Model notu: models/nwp_link.pt linkteki mimarinin, models/nwp_benim.pt benim modelimin ağırlıklarıdır, sözlük dosyanın içindedir. csv dosyaları sonuç ve eğitim geçmişi tablolarıdır.

Veri notu: veri/advs.txt Sherlock Holmes metnidir. Modeller İngilizce metinden öğrenir, anlatım ve arayüz Türkçedir.

Veri kaynağı: https://amanxai.com/2023/07/17/next-word-prediction-model-using-python/ (Sherlock Holmes metni, Embedding ve LSTM)

Hazırlayan: Dr. Gülçin Itırlı Aslan
