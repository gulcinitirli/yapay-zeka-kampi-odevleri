# Yükleme rehberi (GitHub ve Hugging Face Space)

Bu klasörün içindekiler deponun kök dizinine gelmelidir. app.py, README.md ve requirements.txt en üstte durmalıdır.

## GitHub
1. github.com üzerinde yeni bir depo açın (örnek ad: netflix-subscriptions-forecasting).
2. Büyük dosyalar (csv ve joblib) için Git LFS kurun: git lfs install
3. Bu klasörün içinde şunları çalıştırın:
   git init
   git add .
   git commit -m "Netflix abone sayısı tahmini (Netflix Subscriptions Forecasting)"
   git branch -M main
   git remote add origin https://github.com/KULLANICI_ADINIZ/netflix-subscriptions-forecasting.git
   git push -u origin main

## Hugging Face Space
1. huggingface.co üzerinde Settings, Access Tokens bölümünden "write" yetkili bir token alın.
2. New Space seçin, SDK olarak Streamlit seçin, Space'i herkese açık (Public) yapın, ad verin (örnek: netflix-subscriptions-forecasting).
3. Bu klasörün içinde şunları çalıştırın:
   pip install huggingface_hub
   hf auth login
   hf upload KULLANICI_ADINIZ/netflix-subscriptions-forecasting . . --repo-type space
   (Eski sürümlerde komutlar huggingface-cli login ve huggingface-cli upload biçimindedir. hf upload büyük dosyaları kendisi yükler.)
4. Build tamamlanınca uygulama https://huggingface.co/spaces/KULLANICI_ADINIZ/netflix-subscriptions-forecasting adresinde yayında olur.

Notlar:
1. README.md dosyasının en üstündeki başlık bloğunu silmeyin, Space bu bloğa göre çalışır.
2. requirements.txt içindeki statsmodels sürümü modelin kaydedildiği sürümle aynıdır (0.14.4). Kaydedilmiş model dosyası başka bir sürümle açılmayabilir, sürümü değiştirmeyin.
3. Veri dosyası uygulamada geçmiş çizgisini çizmek için kullanılır, silinirse uygulama açılmaz. Defter gerekmez, istenirse yüklemeden çıkarılabilir.
