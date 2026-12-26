Yüz Nirengi Noktası Tespiti (Face_Landmarks_Detection)
Zafer Acar'ın Yapay Zeka Kampı ödevi, Zafer hocanın yöntemiyle yeniden çözüm.

Dosyalar:
  Face_Landmarks_Detection.ipynb: adım adım anlatımlı defter (çıktılarıyla birlikte)
  landmarks_96.npz
  veri/ibug_300W_large_face_landmark_dataset/labels_ibug_300W_train.xml
  veri/ibug_300W_large_face_landmark_dataset/labels_ibug_300W_test.xml
  models/landmarks_resnet18_scratch.pt
  models/landmarks_resnet18_pretrained.pt
  ornek_gorseller/: uygulamada ve defterde denenen örnek görseller
  requirements.txt

Çalıştırma: pip install -r requirements.txt ardından jupyter notebook Face_Landmarks_Detection.ipynb (hücreleri baştan sona çalıştırın). Defter dosyaları kendi klasöründe arar.

Veri notu: ibug 300-W görüntü dosyaları (yaklaşık 1,8 GB) pakete konmadı. Önceden hazırlanmış 96x96 kırpılmış veri landmarks_96.npz ve iki etiket dosyası (xml) defter paketindedir, bu üçü varken defter görüntü dosyalarını indirmez.

Modeller torch.save ile bir sözlük olarak kaydedildi (anahtar state_dict ve ek bilgiler). Yükleme: paket = torch.load("models/<dosya>.pt", map_location="cpu"), sonra model.load_state_dict(paket["state_dict"]). Model sınıfları defterde ve Space paketindeki app.py içinde tanımlıdır.

Veri kaynağı: ibug 300-W (dlib): http://dlib.net/files/data/ibug_300W_large_face_landmark_dataset.tar.gz

Hazırlayan: Dr. Gülçin Itırlı Aslan
