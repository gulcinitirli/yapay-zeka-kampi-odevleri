"""Yerel (internetsiz, anahtarsiz) dil modeli: Qwen2.5 3B Instruct, GGUF, llama.cpp."""
import os

import llama_cpp.llama_cpp as _lc
from llama_cpp import Llama

MODEL_DEPO = "Qwen/Qwen2.5-3B-Instruct-GGUF"
MODEL_DOSYA = "qwen2.5-3b-instruct-q4_k_m.gguf"
_MODEL = None


def model_yolu(klasor="llm"):
    """Model dosyasi yoksa Hugging Face'ten indirir (yaklasik 2 GB)."""
    yol = os.path.join(klasor, MODEL_DOSYA)
    if os.environ.get("YEREL_MODEL_YOLU"):
        return os.environ["YEREL_MODEL_YOLU"]
    if not os.path.exists(yol):
        from huggingface_hub import hf_hub_download
        hf_hub_download(MODEL_DEPO, MODEL_DOSYA, local_dir=klasor)
    return yol


def modeli_yukle(klasor="llm", n_ctx=4096, thread=None):
    global _MODEL
    if _MODEL is None:
        thread = thread or int(os.environ.get("LLM_THREADS", "2"))
        _orig = _lc.llama_model_default_params

        def _p():
            p = _orig()
            p.use_extra_bufts = False
            return p
        _lc.llama_model_default_params = _p
        _MODEL = Llama(model_path=model_yolu(klasor), n_ctx=n_ctx, n_threads=thread,
                       n_threads_batch=thread, seed=7, verbose=False)
    return _MODEL


def sohbet(mesajlar, max_tokens=400, sicaklik=0.0):
    """Mesaj listesini modele verir, metni ve token sayisini dondurur. sicaklik 0 ise cikti tekrarlanabilir."""
    m = modeli_yukle()
    r = m.create_chat_completion(messages=mesajlar, max_tokens=max_tokens, temperature=sicaklik, seed=7)
    return r["choices"][0]["message"]["content"].strip(), r["usage"]["completion_tokens"]
