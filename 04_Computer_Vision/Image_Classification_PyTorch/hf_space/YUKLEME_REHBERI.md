# Yükleme rehberi (GitHub ve Hugging Face Space)

Bu klasörün içindekiler deponun kök dizinine gelmelidir. app.py, README.md ve requirements.txt en üstte durmalıdır.

## GitHub
1. github.com üzerinde yeni bir depo açın (örnek ad: image-classification-pytorch).
2. Büyük dosyalar (pt, npz) için Git LFS kurun: git lfs install
3. Bu klasörün içinde şunları çalıştırın:
   git init
   git add .
   git commit -m "PyTorch ile görüntü sınıflandırma (Image Classification with PyTorch)"
   git branch -M main
   git remote add origin https://github.com/KULLANICI_ADINIZ/image-classification-pytorch.git
   git push -u origin main

## Hugging Face Space
1. huggingface.co üzerinde Settings, Access Tokens bölümünden "write" yetkili bir token alın.
2. New Space seçin, SDK olarak Streamlit seçin, Space'i herkese açık (Public) yapın, ad verin (örnek: image-classification-pytorch).
3. Bu klasörün içinde şunları çalıştırın:
   pip install huggingface_hub
   hf auth login
   hf upload KULLANICI_ADINIZ/image-classification-pytorch . . --repo-type space
   (Eski sürümlerde komutlar huggingface-cli login ve huggingface-cli upload biçimindedir. hf upload büyük dosyaları kendisi yükler.)
4. Build tamamlanınca uygulama https://huggingface.co/spaces/KULLANICI_ADINIZ/image-classification-pytorch adresinde yayında olur. İlk kurulumda torch indirildiği için build birkaç dakika sürebilir.

Notlar:
1. README.md dosyasının en üstündeki başlık bloğunu silmeyin, Space bu bloğa göre çalışır.
2. Modeller CPU üzerinde çalışacak biçimde kaydedildi, ücretsiz CPU Space yeterlidir.
3. Defter uygulamanın çalışması için gerekmez, istenirse yüklemeden çıkarılabilir.
