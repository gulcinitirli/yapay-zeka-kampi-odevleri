Fashion MNIST Yapay Sinir Ağı ile Görsel Sınıflandırma (Image_Classification_ANN)
Zafer Acar'ın Yapay Zeka Kampı ödevi, Zafer hocanın yöntemiyle yeniden çözüm.

Dosyalar:
  Image_Classification_ANN.ipynb: adım adım anlatımlı defter (çıktılarıyla birlikte)
  veri: ann_lib.py (yardımcı fonksiyonlar), veri/ klasörü
  models/ann_en_cok_karisan.csv
  models/ann_gecmis.csv
  models/ann_karisiklik.npy
  models/ann_sinif_raporu.csv
  models/ann_tohumlar.csv
  models/fashion_ann_benim.pt
  models/fashion_ann_link.pt
  models/ornek_test.npz
  requirements.txt

Çalıştırma: pip install -r requirements.txt ardından jupyter notebook Image_Classification_ANN.ipynb (hücreleri baştan sona çalıştırın). Defter dosyaları kendi klasöründe arar.

Model notu: models/fashion_ann_link.pt linkteki mimarinin, models/fashion_ann_benim.pt benim ağımın ağırlıklarıdır (PyTorch). csv ve npy dosyaları sonuç tablolarıdır, ornek_test.npz uygulamada kullanılan 300 test görselidir.

Veri notu: veri/ klasöründe Fashion MNIST dosyaları (fm_*.gz) bulunur, yoksa ann_lib.py internetten indirir.

Veri kaynağı: https://amanxai.com/2020/07/19/image-classification-with-ann/ (Fashion MNIST, Keras 784, 300, 100, 10)

Hazırlayan: Dr. Gülçin Itırlı Aslan
