Planner, Search ve Synthesizer Çoklu Ajan Sistemi (Multi_Agent_Research_Gemini)
Zafer Acar'ın Yapay Zeka Kampı ödevi, Zafer hocanın yöntemiyle yeniden çözüm.

Dosyalar:
  Multi_Agent_Research_Gemini.ipynb: adım adım anlatımlı defter (çıktılarıyla birlikte)
  veri: ajanlar.py, yerel_llm.py
  models/gemini_calismalari.json
  models/gemini_ozet.csv
  models/wiki_cache.json
  requirements.txt

Çalıştırma: pip install -r requirements.txt ardından jupyter notebook Multi_Agent_Research_Gemini.ipynb (hücreleri baştan sona çalıştırın). Defter dosyaları kendi klasöründe arar.

Model notu: Bu defterde model eğitilmedi, ajanlar yerel Qwen2.5 3B Instruct (GGUF, yaklaşık 2 GB) ile çalışır. Dosya llm/ klasöründe yoksa defter Hugging Face'ten kendisi indirir. Çıktılar İngilizce, anlatım Türkçedir. Space'e model konmaz, uygulama models/ içindeki kayıtlı gerçek çalıştırmaları gösterir. Gemini API anahtarı olmadığı için GeminiLLM sınıfı yazıldı ama çalıştırılamadı. Wikipedia sonuçları models/wiki_cache.json içinde önbelleklidir.

Veri notu: Veri yoktur, arama aracı Wikipedia API'sidir.

Veri kaynağı: https://amanxai.com/2025/09/16/building-a-multi-agent-system-using-gemini-api/ (Planner, Search, Synthesizer ajanları)

Hazırlayan: Dr. Gülçin Itırlı Aslan
