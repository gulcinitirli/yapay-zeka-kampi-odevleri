Derin Öğrenmede Veri Artırma (Data_Augmentation_Deep_Learning)
Zafer Acar'ın Yapay Zeka Kampı ödevi, Zafer hocanın yöntemiyle yeniden çözüm.

Dosyalar:
  Data_Augmentation_Deep_Learning.ipynb: adım adım anlatımlı defter (çıktılarıyla birlikte)
  veri: aug_lib.py (yardımcı fonksiyonlar), veri/ klasörü
  models/aug_buyuk_sonuc.csv
  models/aug_ozet.csv
  models/aug_tohumlar.csv
  models/mnist_buyuk_augsuz.pt
  models/mnist_buyuk_benim.pt
  models/mnist_buyuk_link.pt
  models/mnist_kucuk_augsuz.pt
  models/mnist_kucuk_benim.pt
  models/mnist_kucuk_link.pt
  models/ornek_rakam.npz
  requirements.txt

Çalıştırma: pip install -r requirements.txt ardından jupyter notebook Data_Augmentation_Deep_Learning.ipynb (hücreleri baştan sona çalıştırın). Defter dosyaları kendi klasöründe arar.

Model notu: models/mnist_kucuk_*.pt 1024 nöronlu üç ağın (artırmasız, link, benim) tam duyarlıklı ağırlıklarıdır. models/mnist_buyuk_*.pt 4096 nöronlu üç ağın yarı duyarlıklı ağırlıklarıdır ve yalnızca defter paketindedir. csv dosyaları sonuç tablolarıdır.

Veri notu: veri/ klasöründe MNIST dosyaları (mn_*.gz) ve chelsea_cat.png bulunur.

Veri kaynağı: https://amanxai.com/2020/07/20/data-augmentation-in-deep-learning/ (kedi görseli dönüşümleri ve MNIST)

Hazırlayan: Dr. Gülçin Itırlı Aslan
