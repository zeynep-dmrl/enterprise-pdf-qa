# 📚 Enterprise PDF RAG System

Bu proje, **PDF dokümanları üzerinde semantik arama ve soru-cevap (RAG – Retrieval Augmented Generation)** yapılmasını sağlayan uçtan uca bir sistemdir.

Amaç; yüklenen PDF’lerden anlamlı parçalar (chunk) üretmek, bunları **embedding + FAISS** ile indekslemek ve kullanıcı sorularına **kaynak göstererek** doğru cevaplar üretmektir.

---

## 🚀 Özellikler

* 📄 PDF yükleme ve otomatik işleme
* ✂️ Sayfa bazlı chunklama (overlap destekli)
* 🧠 Multilingual embedding modeli
* ⚡ FAISS ile hızlı semantik arama
* 💾 FAISS index’in diskten yüklenmesi (kalıcı yapı)
* 🤖 LLM ile bağlama dayalı cevap üretimi
* 📌 Sayfa & chunk bazlı **kaynak gösterimi**
* 🖥️ Streamlit tabanlı kullanıcı arayüzü
* 🔁 Çoklu PDF yönetimi (aktif / pasif doküman)

---

## 🧠 Sistem Mimarisi (RAG Akışı)

```text
PDF
 ↓
Text Extraction
 ↓
Chunking (page + overlap)
 ↓
Embedding (offline)
 ↓
FAISS Index (diskte saklanır)

-----------------------------

Kullanıcı Sorusu
 ↓
Query Embedding
 ↓
FAISS Similarity Search (Top-K)
 ↓
En alakalı chunk’lar (Context)
 ↓
LLM
 ↓
Cevap + Kaynaklar
```

---

## 🔍 Neden Bu Yaklaşım?

### ❓ LLM’e neden embedding verilmiyor?

LLM yalnızca **doğal dil** ile çalışır. Embedding’ler yalnızca **benzerlik araması** içindir.

Bu nedenle:

* Embedding → FAISS (retrieval için)
* Chunk içerikleri → LLM (cevap üretimi için)

### ❓ FAISS neden diskten yükleniyor?

* PDF her soruda **yeniden işlenmez**
* Embedding maliyeti yalnızca **PDF yüklendiğinde** oluşur
* Uygulama her açıldığında index hızlıca hazır olur

Bu yapı **production-ready RAG** yaklaşımıdır.

---

## 🖥️ Kullanıcı Arayüzü (Streamlit)

* Sol panelden PDF yüklenir
* Chunk size & overlap ayarlanabilir
* PDF işlendiğinde FAISS index oluşturulur
* Kullanıcı soru sorar
* Sistem en alakalı **Top-K chunk**’ı bulur
* LLM cevabı üretir ve **kaynakları gösterir**

> Kaynaklar sayfa ve chunk bilgisiyle birlikte sunulur.

---

## 📂 Proje Yapısı

```text
.
├── app.py                  # Streamlit UI
├── rag_system.py           # RAG pipeline (PDF → FAISS → LLM)
├── data/
│   ├── faiss_index/        # Diskte saklanan FAISS index
│   ├── chunks_metadata.json
│   └── temp_upload.pdf
├── requirements.txt
└── README.md
```

---

## ⚙️ Kurulum

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## 🧪 Kullanılan Teknolojiler

* **Python**
* **Streamlit**
* **LangChain**
* **FAISS**
* **HuggingFace Embeddings**
* **LLM API (Gemini / OpenAI uyumlu)**

---

## 🎯 Projenin Amacı

Bu proje, RAG mimarisini:

* *nedenleriyle*,
* *doğru veri akışıyla*,
* *üretim senaryosuna uygun şekilde*

uygulamayı hedefler.

> “LLM her şeyi yapar” yaklaşımı yerine, **bilgiye erişim + üretim ayrımı** net şekilde kurulmuştur.

---

## 📌 Geliştirme Fikirleri (Opsiyonel)

* Chunk highlighting (cevapta kullanılan cümleler)
* Cross-encoder reranking
* API (FastAPI) entegrasyonu
* RAG evaluation / hallucination analizi


