CrewAI ile Pazar Stratejisi Ajanları (CrewAI_Agents_Market_Strategy)
Zafer Acar'ın Yapay Zeka Kampı ödevi, Zafer hocanın yöntemiyle yeniden çözüm.

Dosyalar:
  CrewAI_Agents_Market_Strategy.ipynb: adım adım anlatımlı defter (çıktılarıyla birlikte)
  veri: ekip.py, yerel_llm.py
  models/crew_calismalari.json
  models/crew_ozet.csv
  models/crew_olcu.csv
  requirements.txt

Çalıştırma: pip install -r requirements.txt ardından jupyter notebook CrewAI_Agents_Market_Strategy.ipynb (hücreleri baştan sona çalıştırın). Defter dosyaları kendi klasöründe arar.

Model notu: Bu defterde model eğitilmedi, ajanlar yerel Qwen2.5 3B Instruct (GGUF, yaklaşık 2 GB) ile çalışır. Dosya llm/ klasöründe yoksa defter Hugging Face'ten kendisi indirir. Çıktılar İngilizce, anlatım Türkçedir. Space'e model konmaz, uygulama models/ içindeki kayıtlı gerçek çalıştırmaları gösterir.

Veri notu: Veri yoktur. models/crew_calismalari.json üç konunun gerçek ekip çıktılarını, crew_ozet.csv ve crew_olcu.csv örtüşme ölçülerini tutar.

Veri kaynağı: https://amanxai.com/2025/07/01/building-ai-agents-with-crewai-using-python/ (Market Research Analyst ve Content Strategist ekibi)

Hazırlayan: Dr. Gülçin Itırlı Aslan
