CIFAR-10 Görüntü Sınıflandırma (Image_Classification_PyTorch)
Zafer Acar'ın Yapay Zeka Kampı ödevi, Zafer hocanın yöntemiyle yeniden çözüm.

Dosyalar:
  Image_Classification_PyTorch.ipynb: adım adım anlatımlı defter (çıktılarıyla birlikte)
  cifar_train.parquet
  cifar_test.parquet
  models/cifar10_lenet_link.pt
  models/cifar10_cnn.pt
  ornek_gorseller/: uygulamada ve defterde denenen örnek görseller
  requirements.txt

Çalıştırma: pip install -r requirements.txt ardından jupyter notebook Image_Classification_PyTorch.ipynb (hücreleri baştan sona çalıştırın). Defter dosyaları kendi klasöründe arar.

Veri notu: CIFAR-10 parquet dosyaları (yaklaşık 143 MB) yalnızca defter paketindedir, Space paketine konmadı.

Modeller torch.save ile bir sözlük olarak kaydedildi (anahtar state_dict ve ek bilgiler). Yükleme: paket = torch.load("models/<dosya>.pt", map_location="cpu"), sonra model.load_state_dict(paket["state_dict"]). Model sınıfları defterde ve Space paketindeki app.py içinde tanımlıdır.

Veri kaynağı: CIFAR-10: https://huggingface.co/datasets/uoft-cs/cifar10 (özgün: https://www.cs.toronto.edu/~kriz/cifar.html)

Hazırlayan: Dr. Gülçin Itırlı Aslan
