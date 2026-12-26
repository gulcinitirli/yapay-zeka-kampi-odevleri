# Yükleme rehberi (GitHub ve Hugging Face Space)

Bu klasörün içindekiler deponun kök dizinine gelmelidir. app.py, README.md ve requirements.txt en üstte durmalıdır.

## GitHub
1. github.com üzerinde yeni bir depo açın (örnek ad: waiter-tips-prediction).
2. Bu klasörün içinde şunları çalıştırın:
   git init
   git add .
   git commit -m "Garson bahşişi tahmini (Waiter Tips Prediction)"
   git branch -M main
   git remote add origin https://github.com/KULLANICI_ADINIZ/waiter-tips-prediction.git
   git push -u origin main

## Hugging Face Space
1. huggingface.co üzerinde Settings, Access Tokens bölümünden "write" yetkili bir token alın.
2. New Space seçin, SDK olarak Streamlit seçin, Space'i herkese açık (Public) yapın, ad verin (örnek: waiter-tips-prediction).
3. Bu klasörün içinde şunları çalıştırın:
   pip install huggingface_hub
   hf auth login
   hf upload KULLANICI_ADINIZ/waiter-tips-prediction . . --repo-type space
   (Eski sürümlerde komutlar huggingface-cli login ve huggingface-cli upload biçimindedir.)
4. Build tamamlanınca uygulama https://huggingface.co/spaces/KULLANICI_ADINIZ/waiter-tips-prediction adresinde yayında olur.

Notlar:
1. README.md dosyasının en üstündeki başlık bloğunu silmeyin, Space bu bloğa göre çalışır.
2. requirements.txt içindeki sürümler modelin kaydedildiği sürümlerle aynıdır, değiştirmeyin.
