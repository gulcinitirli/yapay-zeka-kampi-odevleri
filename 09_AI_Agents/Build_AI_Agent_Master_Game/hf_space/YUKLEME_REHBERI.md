# Yükleme rehberi (GitHub ve Hugging Face Space)

Bu klasörün içindekiler deponun kök dizinine gelmelidir. app.py, README.md ve requirements.txt en üstte durmalıdır.

## GitHub
1. github.com üzerinde yeni bir depo açın (örnek ad: build-ai-agent-master-game).
2. Büyük dosyalar (pt, joblib, csv) için Git LFS kurun: git lfs install
3. Bu klasörün içinde şunları çalıştırın:
   git init
   git add .
   git commit -m "oyun öğrenen yapay zeka ajanı (Build an AI Agent to Master a Game)"
   git branch -M main
   git remote add origin https://github.com/KULLANICI_ADINIZ/build-ai-agent-master-game.git
   git push -u origin main

## Hugging Face Space
1. huggingface.co üzerinde Settings, Access Tokens bölümünden "write" yetkili bir token alın.
2. New Space seçin, SDK olarak Streamlit seçin, Space'i herkese açık (Public) yapın, ad verin (örnek: build-ai-agent-master-game).
3. Bu klasörün içinde şunları çalıştırın:
   pip install huggingface_hub
   hf auth login
   hf upload KULLANICI_ADINIZ/build-ai-agent-master-game . . --repo-type space
   (Eski sürümlerde komutlar huggingface-cli login ve huggingface-cli upload biçimindedir. hf upload büyük dosyaları kendisi yükler.)
4. Build tamamlanınca uygulama https://huggingface.co/spaces/KULLANICI_ADINIZ/build-ai-agent-master-game adresinde yayında olur.

Notlar:
1. README.md dosyasının en üstündeki başlık bloğunu silmeyin, Space bu bloğa göre çalışır.
2. Modeller CPU üzerinde çalışacak biçimde kaydedildi, ücretsiz CPU Space yeterlidir.
3. Defter uygulamanın çalışması için gerekmez, istenirse yüklemeden çıkarılabilir.
