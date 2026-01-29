"""
Streamlit RAG Arayüzü

Her açılışta:
- FAISS index diskten yüklenir (hızlı)
- Embedding model bellekte tutulur (singleton)
- Yeni embedding OLUŞTURULMAZ!
"""

import streamlit as st
from rag_system import (
    load_faiss,
    answer_question,
    process_new_pdf,
    index_exists,
    load_chunks_metadata,
    clear_faiss_index,
    CHUNKS_METADATA_FILE,
)
from utils import (
    create_document_id,
    get_active_chat_history,
    add_to_chat_history,
    reset_system,
)
from pathlib import Path
from datetime import datetime

# ========================================
# SAYFA AYARLARI
# ========================================

st.set_page_config(page_title="PDF RAG Sistemi", page_icon="📚", layout="wide")

# ========================================
# SESSION STATE BAŞLATMA
# ========================================

if "index_loaded" not in st.session_state:
    st.session_state.index_loaded = False


if "documents" not in st.session_state:
    st.session_state.documents = {}

if "active_document_id" not in st.session_state:
    st.session_state.active_document_id = None

if "reset_counter" not in st.session_state:
    st.session_state.reset_counter = 0

# ========================================
# SIDEBAR - PDF YÜKLEME
# ========================================

with st.sidebar:
    st.header("📤 PDF Yönetimi")

    # Mevcut index durumu
    if st.session_state.get("index_loaded", False):
        st.success("✅ FAISS index aktif")

        # Chunk istatistikleri
        try:
            chunks = load_chunks_metadata(CHUNKS_METADATA_FILE)
            st.metric("Toplam Chunk", len(chunks))

            pages = set(c["page"] for c in chunks)
            st.metric("Toplam Sayfa", len(pages))
        except:
            pass
    else:
        st.error("❌ Index yüklü değil")

    st.divider()

    if st.session_state.documents:
        st.subheader("📄 Yüklü Dökümanlar")

        for doc_id, doc_data in st.session_state.documents.items():
            is_active = doc_id == st.session_state.active_document_id

            with st.container():
                if is_active:
                    st.markdown(f"**🟢 {doc_data['name']}**")
                else:
                    st.markdown(f"⚪ {doc_data['name']}")

                st.caption(f"📅 {doc_data['upload_time']}")
                st.caption(f"💬 {len(doc_data['chat_history'])} sohbet")
                st.caption(
                    f"📊 {doc_data['chunk_count']} chunk, {doc_data['page_count']} sayfa"
                )
                st.divider()

        st.caption("⚠️ Not: Şu anda sadece son yüklenen döküman aktiftir.")
    else:
        st.info("Henüz döküman yüklenmedi")

    st.divider()

    # Yeni PDF yükleme
    st.subheader("🆕 Yeni PDF Ekle")
    st.info(
        "💡 Yeni PDF yüklendiğinde:\n- Önceki döküman pasif olur\n- Yeni döküman için yeni index oluşturulur"
    )

    uploaded_file = st.file_uploader(
        "PDF dosyası seçin",
        type=["pdf"],
        help="PDF yüklendiğinde index yeniden oluşturulacak",
        key=f"file_upload_{st.session_state.reset_counter}",
    )

    col1, col2 = st.columns(2)
    with col1:
        chunk_size = st.number_input("Chunk Size", value=800, min_value=100)
    with col2:
        overlap = st.number_input("Overlap", value=150, min_value=0)

    if uploaded_file is not None:
        if st.button("🚀 PDF'i İşle", type="primary"):
            # PDF'i geçici dosyaya kaydet
            temp_path = "data/temp_upload.pdf"
            Path("data").mkdir(exist_ok=True)

            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getvalue())

            # İşle
            with st.spinner("PDF işleniyor... (Bu birkaç dakika sürebilir)"):
                try:
                    if st.session_state.index_loaded:
                        clear_faiss_index()
                        if "vectorstore" in st.session_state:
                            del st.session_state.vectorstore

                    process_new_pdf(temp_path, chunk_size=chunk_size, overlap=overlap)

                    # Index'i yeniden yükle
                    st.session_state.vectorstore = load_faiss()
                    st.session_state.index_loaded = True

                    # Yeni döküman bilgisi ekle
                    document_id = create_document_id()
                    chunks = load_chunks_metadata(CHUNKS_METADATA_FILE)
                    pages = set(c["page"] for c in chunks)

                    st.session_state.documents[document_id] = {
                        "doc_id": document_id,
                        "name": uploaded_file.name,
                        "upload_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "page_count": len(pages),
                        "chunk_count": len(chunks),
                        "chat_history": [],
                    }
                    st.session_state.active_document_id = document_id

                    st.success("✅ PDF başarıyla işlendi!")
                    st.rerun()

                except Exception as e:
                    st.error(f"❌ Hata: {e}")

    st.divider()

    if st.session_state.active_document_id:
        # Geçmişi temizle
        if st.button("🗑️ Geçmişi Temizle"):
            doc = st.session_state.documents.get(
                st.session_state.active_document_id, {}
            )
            if doc:
                doc["chat_history"] = []
                st.success("✅ Geçmiş temizlendi!")
                st.rerun()

    # Geçmişi temizle
    if st.button("🔄 Sistemi Sıfırla"):
        reset_system()
        st.success("✅ Döküman ve index temizlendi!")
        st.rerun()


# ========================================
# ANA SAYFA
# ========================================

st.title("📚 PDF Question Answering Sistemi")
st.markdown("*Multilingual Embeddings + FAISS + Gemini*")

if st.session_state.active_document_id:
    doc = st.session_state.documents.get(st.session_state.active_document_id, {})
    if doc:
        st.info(
            f"📄 Aktif Döküman: **{doc['name']}** | "
            f"📅 {doc['upload_time']} | "
            f"📊 {doc['chunk_count']} chunk, {doc['page_count']} sayfa"
        )

# Index durumu kontrolü
if not st.session_state.get("index_loaded", False):
    st.warning("👈 Lütfen önce sol taraftan bir PDF yükleyin")
    st.stop()

# ========================================
# SORU SORMA BÖLÜMÜ
# ========================================

st.subheader("❓ Soru Sor")

# Soru input
question = st.text_area(
    "Sorunuzu yazın:",
    height=100,
    placeholder="Örnek: Bu belgede hangi konular ele alınmıştır?",
    key=f"question_input_{st.session_state.reset_counter}",
)

col1, col2, col3 = st.columns([1, 1, 4])
with col1:
    top_k = st.number_input("Top K", min_value=1, max_value=10, value=3)
with col2:
    ask_button = st.button("🔍 Sor", type="primary")

# Soru işleme
if ask_button and question:
    with st.spinner("🤖 Cevap hazırlanıyor..."):
        try:
            # FAISS zaten yüklü, sadece sor!
            result = answer_question(question, top_k=top_k)

            # Chat geçmişine ekle
            add_to_chat_history(question, result["answer"], result["sources"])

            st.rerun()

        except Exception as e:
            st.error(f"❌ Hata: {e}")

# ========================================
# CHAT GEÇMİŞİ
# ========================================
chat_history = get_active_chat_history()


if chat_history:
    st.divider()
    st.subheader("💬 Sohbet Geçmişi")

    for i, chat in enumerate(reversed(chat_history)):
        with st.container():
            st.markdown(
                f"**Soru {len(chat_history) - i}:** ⏰ {chat.get('timestamp', '')}"
            )
            st.info(chat["question"])

            st.markdown("**Cevap:**")
            st.success(chat["answer"])

            # Kaynaklar
            with st.expander("📄 Kaynaklar"):
                for j, doc in enumerate(chat["sources"], 1):

                    st.markdown(
                        f"""
                        **Kaynak {j}** 
                        (Sayfa {doc.metadata['page']}, Chunk {doc.metadata['chunk_id']})
                        """
                    )

                    clean_text = " ".join(doc.page_content.split())
                    st.text(
                        clean_text[:500] + "..."
                        if len(clean_text) > 500
                        else clean_text
                    )
                    if j < len(chat["sources"]):
                        st.divider()

            st.markdown("---")

# ========================================
# FOOTER
# ========================================

st.divider()
st.caption("🔒 RAG Sistemi | FAISS Index: Diskten Yükleniyor (Hızlı)")

# Debug bilgisi
with st.expander("🔧 Debug Bilgisi"):
    st.write(
        "Index Durumu:",
        "✅ Yüklü" if st.session_state.get("index_loaded") else "❌ Yüklü Değil",
    )
    st.write("Toplam Döküman:", len(st.session_state.documents))
    st.write("Aktif Döküman:", st.session_state.active_document_id)
    if st.session_state.active_document_id:
        doc = st.session_state.documents.get(st.session_state.active_document_id)
        if doc:
            st.write("Aktif Döküman Adı:", doc["name"])
            st.write("Aktif Döküman Sohbet Sayısı:", len(doc["chat_history"]))
    st.write("Reset Counter:", st.session_state.reset_counter)
