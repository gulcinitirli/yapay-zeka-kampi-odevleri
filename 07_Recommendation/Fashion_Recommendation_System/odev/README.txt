Moda Görsel Öneri Sistemi (Fashion_Recommendation_System)
Zafer Acar'ın Yapay Zeka Kampı ödevi, Zafer hocanın yöntemiyle yeniden çözüm.

Dosyalar:
  Fashion_Recommendation_System.ipynb: adım adım anlatımlı defter (çıktılarıyla birlikte)
  veri: women_fashion/
  models/vgg16_features.pt
  models/fashion_model.joblib
  requirements.txt

Çalıştırma: pip install -r requirements.txt ardından jupyter notebook Fashion_Recommendation_System.ipynb (hücreleri baştan sona çalıştırın). Defter dosyaları kendi klasöründe arar.

Model notu: vgg16_features.pt: ImageNet ile eğitilmiş VGG16 evrişim katmanlarının state_dict dosyası (yaklaşık 59 MB, Git LFS gerekir). fashion_model.joblib: sözlük, anahtarlar dosyalar, cnn (96x512), renk_hist (96x108), beta, renk, tur. Yükleme: torchvision.models.vgg16(weights=None).features.load_state_dict(torch.load("models/vgg16_features.pt")).

Veri notu: Görseller women_fashion klasöründedir. Tür etiketleri dosya adından çıkarılmıştır.

Veri kaynağı: https://amanxai.com/2024/02/05/fashion-recommendation-system-using-image-features/ (96 kadın modası görseli, ödev sayfasındaki veri)

Hazırlayan: Dr. Gülçin Itırlı Aslan
