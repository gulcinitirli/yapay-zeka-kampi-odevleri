Evcil Hayvan Görüntü Bölütleme (Image_Segmentation)
Zafer Acar'ın Yapay Zeka Kampı ödevi, Zafer hocanın yöntemiyle yeniden çözüm.

Dosyalar:
  Image_Segmentation.ipynb: adım adım anlatımlı defter (çıktılarıyla birlikte)
  (veri pakette yok, aşağıya bakın)
  models/pets_unet.pt
  ornek_gorseller/: uygulamada ve defterde denenen örnek görseller
  requirements.txt

Çalıştırma: pip install -r requirements.txt ardından jupyter notebook Image_Segmentation.ipynb (hücreleri baştan sona çalıştırın). Defter dosyaları kendi klasöründe arar.

Veri notu: Oxford-IIIT Pet verisi (yaklaşık 792 MB) pakete konmadı. Defterin veri indirme hücreleri verileri robots.ox.ac.uk adresinden indirir, veri klasörü adı veri olmalıdır.

Modeller torch.save ile bir sözlük olarak kaydedildi (anahtar state_dict ve ek bilgiler). Yükleme: paket = torch.load("models/<dosya>.pt", map_location="cpu"), sonra model.load_state_dict(paket["state_dict"]). Model sınıfları defterde ve Space paketindeki app.py içinde tanımlıdır.

Veri kaynağı: Oxford-IIIT Pet: https://www.robots.ox.ac.uk/~vgg/data/pets/

Hazırlayan: Dr. Gülçin Itırlı Aslan
