CartPole Oyununu Öğrenen Yapay Zeka Ajanı (Build_AI_Agent_Master_Game)
Zafer Acar'ın Yapay Zeka Kampı ödevi, Zafer hocanın yöntemiyle yeniden çözüm.

Dosyalar:
  Build_AI_Agent_Master_Game.ipynb: adım adım anlatımlı defter (çıktılarıyla birlikte)
  veri: kartpol.py, imgs
  models/dqn_cartpole.joblib
  models/checkpoint.pth
  models/egitim_ozeti.csv
  requirements.txt

Çalıştırma: pip install -r requirements.txt ardından jupyter notebook Build_AI_Agent_Master_Game.ipynb (hücreleri baştan sona çalıştırın). Defter dosyaları kendi klasöründe arar.

Model notu: models/dqn_cartpole.joblib benim DQN ajanımın ağırlıklarıdır, checkpoint.pth PyTorch kaydıdır, egitim_ozeti.csv tohum ve episod özetidir. Linkteki ajan defterde yeniden eğitilir.

Veri notu: Veri yoktur, ortam gymnasium kütüphanesindeki CartPole v1'dir. Döngüler kartpol.py içindedir.

Veri kaynağı: https://amanxai.com/2025/09/09/build-an-ai-agent-to-master-a-game-using-python/ (CartPole v1, gymnasium)

Hazırlayan: Dr. Gülçin Itırlı Aslan
