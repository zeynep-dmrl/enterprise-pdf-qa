"""
Temiz RAG Sistemi
- PDF işleme
- FAISS index oluşturma ve kaydetme
- FAISS index yükleme
- Soru cevaplama
"""

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
import google.generativeai as genai
import os
from pathlib import Path
import json
import shutil

# ========================================
# GLOBAL AYARLAR
# ========================================

GOOGLE_API_KEY = "your_api_key_here"  # Buraya kendi API anahtarınızı ekleyin
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
FAISS_INDEX_DIR = "faiss_index"
CHUNKS_METADATA_FILE = "chunks_metadata.json"

# Global değişkenler
_embedding_model = None
_vectorstore = None

# Gemini yapılandırma
genai.configure(api_key=GOOGLE_API_KEY)


# ========================================
# 1. PDF İŞLEME (Sadece bir kez)
# ========================================


def load_pdf(pdf_path: str) -> list[dict]:
    """PDF'den sayfa metinlerini çıkar"""
    print(f"📄 PDF yükleniyor: {pdf_path}")
    reader = PdfReader(pdf_path)
    pages = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text.strip():  # Boş sayfaları atla
            pages.append({"page": i + 1, "text": text})

    print(f"✓ {len(pages)} sayfa yüklendi")
    return pages


def create_chunks(
    pages: list[dict], chunk_size: int = 800, overlap: int = 150
) -> list[dict]:
    """Sayfaları chunk'lara böl"""
    print(f"✂️  Chunk'lara bölünüyor (size={chunk_size}, overlap={overlap})")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=len,
    )

    all_chunks = []
    chunk_id = 0

    for page in pages:
        page_num = page["page"]
        page_text = page["text"]

        # Metni chunk'lara böl
        text_chunks = text_splitter.split_text(page_text)

        # Her chunk için pozisyon bilgisi
        cursor = 0
        for chunk_text in text_chunks:
            start_char = cursor
            end_char = start_char + len(chunk_text)

            all_chunks.append(
                {
                    "chunk_id": chunk_id,
                    "page": page_num,
                    "text": chunk_text,
                    "start_char": start_char,
                    "end_char": end_char,
                }
            )

            chunk_id += 1
            cursor = end_char - overlap

    print(f"✓ {len(all_chunks)} chunk oluşturuldu")
    return all_chunks


def save_chunks_metadata(chunks: list[dict], filepath: str = CHUNKS_METADATA_FILE):
    """Chunk metadata'yı JSON olarak kaydet"""
    print(f"💾 Chunk metadata kaydediliyor: {filepath}")
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    print(f"✓ Metadata kaydedildi")


def load_chunks_metadata(filepath: str = CHUNKS_METADATA_FILE) -> list[dict]:
    """Chunk metadata'yı JSON'dan yükle"""
    print(f"📂 Chunk metadata yükleniyor: {filepath}")
    with open(filepath, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"✓ {len(chunks)} chunk metadata yüklendi")
    return chunks


# ========================================
# 2. EMBEDDING MODEL (Singleton)
# ========================================


def get_embedding_model() -> HuggingFaceEmbeddings:
    """Embedding modelini yükle (bir kez, singleton)"""
    global _embedding_model

    if _embedding_model is None:
        print(f"🤖 Embedding modeli yükleniyor: {EMBEDDING_MODEL_NAME}")
        _embedding_model = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            encode_kwargs={"normalize_embeddings": True},
        )
        print("✓ Embedding modeli hazır")

    return _embedding_model


# ========================================
# 3. FAISS İŞLEMLERİ
# ========================================


def chunks_to_documents(chunks: list[dict]) -> list[Document]:
    """Chunk'ları LangChain Document formatına çevir"""
    documents = []
    for chunk in chunks:
        doc = Document(
            page_content=chunk["text"],
            metadata={
                "chunk_id": chunk["chunk_id"],
                "page": chunk["page"],
                "start_char": chunk.get("start_char", 0),
                "end_char": chunk.get("end_char", 0),
            },
        )
        documents.append(doc)
    return documents


def build_and_save_faiss(chunks: list[dict], index_dir: str = FAISS_INDEX_DIR):
    """
    FAISS index oluştur ve kaydet (SADECE BİR KEZ ÇALIŞIR)

    Bu fonksiyonu sadece:
    - Yeni bir PDF işlediğinizde
    - Index'i silip yeniden oluşturmak istediğinizde çalıştırın
    """
    print("\n" + "=" * 60)
    print("🏗️  FAISS INDEX OLUŞTURULUYOR...")
    print("=" * 60)

    # 1. Embedding modelini al
    embedding_model = get_embedding_model()

    # 2. Chunk'ları Document'lara çevir
    documents = chunks_to_documents(chunks)
    print(f"📝 {len(documents)} document hazırlandı")

    # 3. FAISS index oluştur
    print("⚙️  FAISS index oluşturuluyor (embedding'ler hesaplanıyor)...")
    vectorstore = FAISS.from_documents(documents=documents, embedding=embedding_model)

    # 4. Index'i diske kaydet
    print(f"💾 FAISS index kaydediliyor: {index_dir}/")
    vectorstore.save_local(index_dir)

    # 5. Chunk metadata'yı da kaydet
    save_chunks_metadata(chunks)

    print("\n" + "=" * 60)
    print("✅ FAISS INDEX BAŞARIYLA KAYDEDİLDİ!")
    print(f"   Konum: {index_dir}/")
    print(f"   Chunk sayısı: {len(chunks)}")
    print("=" * 60 + "\n")

    return vectorstore


def load_faiss(index_dir: str = FAISS_INDEX_DIR) -> FAISS:
    """
    FAISS index'i diskten yükle (HIZLI - Her seferinde bu çalışır)

    Bu fonksiyon:
    - Streamlit her açılışta
    - API her başlatıldığında
    - Soru sormak istediğinizde çalışır
    """
    global _vectorstore

    # Eğer zaten yüklenmişse tekrar yükleme
    if _vectorstore is not None:
        print("✓ FAISS index zaten bellekte")
        return _vectorstore

    print("\n" + "=" * 60)
    print("📂 FAISS INDEX YÜKLENIYOR...")
    print("=" * 60)

    # Index var mı kontrol et
    if not Path(index_dir).exists():
        raise FileNotFoundError(
            f"❌ FAISS index bulunamadı: {index_dir}/\n"
            f"Önce build_and_save_faiss() ile index oluşturun!"
        )

    # 1. Embedding modelini al
    embedding_model = get_embedding_model()

    # 2. FAISS index'i yükle
    print(f"⚙️  Index yükleniyor: {index_dir}/")
    _vectorstore = FAISS.load_local(
        index_dir, embeddings=embedding_model, allow_dangerous_deserialization=True
    )

    print("\n" + "=" * 60)
    print("✅ FAISS INDEX BAŞARIYLA YÜKLENDİ!")
    print("   (Artık soru sorabilirsiniz)")
    print("=" * 60 + "\n")

    return _vectorstore


def clear_faiss_index():
    """FAISS index'i ve metadata'yı sil"""
    global _vectorstore

    if Path(FAISS_INDEX_DIR).exists():
        shutil.rmtree(FAISS_INDEX_DIR)
        print(f"✓ FAISS index dizini silindi: {FAISS_INDEX_DIR}/")
    if Path(CHUNKS_METADATA_FILE).exists():
        os.remove(CHUNKS_METADATA_FILE)
        print(f"✓ Chunk metadata dosyası silindi: {CHUNKS_METADATA_FILE}")

    _vectorstore = None
    print("✓ Bellekteki vectorstore temizlendi")


# ========================================
# 4. RETRIEVAL (Arama)
# ========================================


def search_similar_chunks(query: str, top_k: int = 3) -> list[Document]:
    """
    Sorguya en benzer chunk'ları bul

    Args:
        query: Kullanıcı sorusu
        top_k: Kaç chunk döndürülecek

    Returns:
        En benzer chunk'lar (LangChain Document formatında)
    """
    # FAISS index'i yükle (eğer yüklü değilse)
    vectorstore = load_faiss()

    # Arama yap
    print(f"🔍 Arama yapılıyor: '{query[:50]}...'")
    docs = vectorstore.similarity_search(query, k=top_k)

    print(f"✓ {len(docs)} benzer chunk bulundu")
    for i, doc in enumerate(docs, 1):
        print(
            f"  {i}. Sayfa {doc.metadata.get('page')}, Chunk {doc.metadata.get('chunk_id')}"
        )

    return docs


# ========================================
# 5. LLM (Cevap Üretme)
# ========================================


def build_context(docs: list[Document]) -> str:
    """Document'lardan bağlam oluştur"""
    return "\n\n".join(
        f"[Sayfa {doc.metadata.get('page')}, Chunk {doc.metadata.get('chunk_id')}]\n{doc.page_content}"
        for doc in docs
    )


def build_prompt(context: str, question: str) -> str:
    """LLM için prompt oluştur"""
    return f"""Sen bir akademik belge analiz asistanısın.
Sadece aşağıdaki bağlamı kullanarak soruyu cevapla.
Eğer cevap bağlamda yoksa "Belgede bulunmamaktadır" de.

BAĞLAM:
{context}

SORU:
{question}

CEVAP:"""


def ask_llm(prompt: str) -> str:
    """Gemini'ye sor"""
    model = genai.GenerativeModel("models/gemini-2.5-flash")

    response = model.generate_content(
        prompt, generation_config=genai.GenerationConfig(temperature=0.0)
    )

    return response.text


def answer_question(query: str, top_k: int = 3) -> dict:
    """
    Soruya cevap ver (Ana fonksiyon)

    Args:
        query: Kullanıcı sorusu
        top_k: Kaç chunk kullanılacak

    Returns:
        {
            "answer": str,
            "sources": list[Document]
        }
    """
    # 1. Benzer chunk'ları bul
    docs = search_similar_chunks(query, top_k=top_k)

    # 2. Bağlam oluştur
    context = build_context(docs)

    # 3. Prompt oluştur
    prompt = build_prompt(context, query)

    # 4. LLM'den cevap al
    print("🤖 LLM'den cevap alınıyor...")
    answer = ask_llm(prompt)
    print("✓ Cevap hazır")

    return {"answer": answer, "sources": docs}


# ========================================
# 6. YARDIMCI FONKSİYONLAR
# ========================================


def index_exists() -> bool:
    """FAISS index var mı?"""
    return Path(FAISS_INDEX_DIR).exists()


def process_new_pdf(pdf_path: str, chunk_size: int = 800, overlap: int = 150):
    """
    Yeni bir PDF'i işle ve index oluştur

    Bu fonksiyonu SADECE:
    - İlk kurulumda
    - Yeni PDF eklendiğinde çalıştırın
    """
    print("\n" + "🆕 YENİ PDF İŞLENİYOR ".center(60, "="))

    # 1. PDF'i yükle
    pages = load_pdf(pdf_path)

    # 2. Chunk'lara böl
    chunks = create_chunks(pages, chunk_size=chunk_size, overlap=overlap)

    # 3. FAISS index oluştur ve kaydet
    build_and_save_faiss(chunks)

    print("=" * 60 + "\n")
    print("✅ PDF başarıyla işlendi ve index kaydedildi!")
    print(f"   Artık bu PDF'e soru sorabilirsiniz.\n")


# ========================================
# 7. KULLANIM ÖRNEKLERİ
# ========================================

if __name__ == "__main__":

    # ================================================
    # SENARYO 1: İLK KULLANIM (PDF işle, index oluştur)
    # ================================================

    if not index_exists():
        print("\n⚠️  FAISS index bulunamadı. İlk kurulum yapılıyor...\n")

        pdf_path = "data/sample.pdf"
        process_new_pdf(pdf_path, chunk_size=800, overlap=150)

    else:
        print("\n✓ FAISS index mevcut. Yükleme yapılacak.\n")

    # ================================================
    # SENARYO 2: NORMAL KULLANIM (Index'i yükle, sor)
    # ================================================

    # Index'i yükle (ilk seferde yükler, sonra cache'ten alır)
    vectorstore = load_faiss()

    # Soru sor
    query = "Bu çalışmada cinsiyet yanlılığı nasıl ele alınmış?"

    result = answer_question(query, top_k=3)

    print("\n" + "=" * 60)
    print("📝 SORU VE CEVAP")
    print("=" * 60)
    print(f"\nSoru: {query}")
    print(f"\nCevap:\n{result['answer']}")
    print("\nKaynaklar:")
    for i, doc in enumerate(result["sources"], 1):
        print(f"  {i}. Sayfa {doc.metadata['page']}, Chunk {doc.metadata['chunk_id']}")
    print("\n" + "=" * 60 + "\n")
