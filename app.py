import base64
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from lib import db, rag

st.set_page_config(page_title="Multimodal RAG", page_icon="🔍", layout="wide")
st.title("Multimodal RAG with Gemini Embedding")

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Top K results", 1, 50, 10)
    threshold = st.slider("Similarity threshold", 0.0, 1.0, 0.3, 0.05)
    filter_type = st.selectbox(
        "Content type filter",
        ["all", "text", "image", "pdf", "audio", "video"],
    )

    @st.cache_data(ttl=60)
    def _collections():
        return db.get_collections()

    try:
        collections = _collections()
    except Exception:
        collections = []
    filter_collection = st.selectbox(
        "Collection filter",
        ["all"] + collections,
    )

    use_reasoning = st.checkbox("Use reasoning", value=True)
    use_hybrid = st.checkbox("Hybrid search (vector + text)", value=False)

    st.divider()
    st.header("Database Stats")
    if st.button("Refresh stats"):
        st.cache_data.clear()

    @st.cache_data(ttl=30)
    def _stats():
        return db.get_stats()

    try:
        stats = _stats()
        st.metric("Total documents", stats["total"])
        for ctype, count in stats["by_type"].items():
            st.metric(ctype.capitalize(), count)
    except Exception as e:
        st.error(f"Could not load stats: {e}")

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab_upload, tab_search, tab_chat, tab_browse = st.tabs(["Upload & Embed", "Search", "Chat", "Browse"])

# ── Tab 1: Upload & Embed ───────────────────────────────────────────────────
with tab_upload:
    st.subheader("Upload files to embed")
    uploaded_files = st.file_uploader(
        "Choose one or more files",
        type=["txt", "md", "png", "jpg", "jpeg", "webp", "gif", "pdf", "mp3", "wav", "mp4", "mov", "avi"],
        accept_multiple_files=True,
    )
    title = st.text_input("Document title (applied to all files)", placeholder="My document")
    col_choice = st.selectbox("Collection", collections + ["+ New collection..."], key="upload_col")
    if col_choice == "+ New collection...":
        col_choice = st.text_input("New collection name")

    if uploaded_files and title and col_choice:
        if st.button("Embed & Store", type="primary"):
            total_stored = 0
            for file_idx, uploaded in enumerate(uploaded_files):
                st.write(f"**Processing {file_idx+1}/{len(uploaded_files)}: {uploaded.name}**")
                progress_bar = st.progress(0)
                status_text = st.empty()
                def on_progress(msg: str, current: int, total: int, _bar=progress_bar, _st=status_text):
                    _st.text(msg)
                    _bar.progress(min(current / total, 1.0) if total > 0 else 0)

                try:
                    file_bytes = uploaded.read()
                    mime = uploaded.type or "application/octet-stream"
                    status_text.text("Chunking...")
                    results = rag.ingest(
                        file_bytes=file_bytes,
                        filename=uploaded.name,
                        title=title,
                        mime_type=mime,
                        collection=col_choice,
                        on_progress=on_progress,
                    )
                    progress_bar.progress(100)
                    status_text.text("Done!")
                    total_stored += len(results)
                except Exception as e:
                    st.error(f"Error processing {uploaded.name}: {e}")
                    raise
            st.success(f"Stored {total_stored} chunk(s) across {len(uploaded_files)} file(s)")
            st.cache_data.clear()
            st.rerun()
    elif uploaded_files and (not title or not col_choice):
        st.warning("Please enter a document title and select a collection.")

# ── Tab 2: Search ───────────────────────────────────────────────────────────
with tab_search:
    st.subheader("Query your documents")
    query_text = st.text_area("Enter your query", height=100)

    if st.button("Search", type="primary", key="search_btn"):
        if not query_text.strip():
            st.warning("Please enter a query.")
        else:
            with st.spinner("Searching..."):
                try:
                    result = rag.query(
                        query_text=query_text.strip(),
                        top_k=top_k,
                        threshold=threshold,
                        filter_type=filter_type,
                        filter_collection=filter_collection,
                        use_reasoning=use_reasoning,
                        use_hybrid=use_hybrid,
                    )
                except Exception as e:
                    st.error(f"Search error: {e}")
                    raise

            if result["answer"]:
                st.subheader("Answer")
                st.markdown(result["answer"])

            st.subheader(f"Sources ({len(result['sources'])} matches)")
            if not result["sources"]:
                st.info("No matching documents found. Try lowering the similarity threshold.")

            for src in result["sources"]:
                sim = src.get("similarity", 0)
                with st.expander(
                    f"[{sim:.3f}] {src['title']} — {src['original_filename']} "
                    f"(chunk {src['chunk_index']}/{src['chunk_total']}, {src['content_type']})",
                    expanded=src["content_type"] in ("image", "video"),
                ):
                    if src["content_type"] == "image" and src.get("file_data"):
                        file_data = src["file_data"]
                        if file_data.startswith("storage:"):
                            url = db.get_file_url(file_data[8:])
                            st.image(url, caption=src["original_filename"], width="stretch")
                        else:
                            st.image(base64.b64decode(file_data), caption=src["original_filename"], width="stretch")
                    elif src["content_type"] == "video" and src.get("file_data"):
                        file_data = src["file_data"]
                        mime = (src.get("metadata") or {}).get("mime_type", "video/mp4")
                        if file_data.startswith("storage:"):
                            url = db.get_file_url(file_data[8:])
                            st.video(url, format=mime)
                        else:
                            st.video(base64.b64decode(file_data), format=mime)
                    elif src["content_type"] == "audio" and src.get("file_data"):
                        file_data = src["file_data"]
                        mime = (src.get("metadata") or {}).get("mime_type", "audio/mpeg")
                        if file_data.startswith("storage:"):
                            audio_bytes = db.download_file(file_data[8:])
                            st.audio(audio_bytes, format=mime)
                        else:
                            st.audio(base64.b64decode(file_data), format=mime)
                    elif src.get("text_content"):
                        st.text(src["text_content"][:2000])
                    else:
                        st.caption(f"Non-text content ({src['content_type']})")
                    if src.get("metadata"):
                        st.json(src["metadata"])

# ── Tab 3: Chat ────────────────────────────────────────────────────────────
with tab_chat:
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "chat_sources" not in st.session_state:
        st.session_state.chat_sources = {}

    # Display full chat history
    for idx, msg in enumerate(st.session_state.chat_history):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and idx in st.session_state.chat_sources:
                sources = st.session_state.chat_sources[idx]
                with st.expander(f"Sources ({len(sources)})"):
                    for src in sources:
                        sim = src.get("similarity", 0)
                        st.caption(
                            f"[{sim:.3f}] "
                            f"{src['original_filename']} "
                            f"({src['content_type']})"
                        )

    if prompt := st.chat_input("Ask a question..."):
        st.session_state.chat_history.append(
            {"role": "user", "content": prompt}
        )

        # Build conversation context for follow-ups
        prior = ""
        if len(st.session_state.chat_history) > 1:
            prior = "\n".join(
                f"{m['role']}: {m['content']}"
                for m in st.session_state.chat_history[:-1]
            )

        result = rag.query(
            query_text=prompt,
            top_k=top_k,
            threshold=threshold,
            filter_type=filter_type,
            filter_collection=filter_collection,
            use_reasoning=True,
            use_hybrid=use_hybrid,
        )

        if prior and result["sources"]:
            from lib import reasoning as _r
            answer = _r.reason_with_context(
                prompt, result["sources"], prior,
            )
        else:
            answer = result.get("answer") or "No answer found."

        assistant_idx = len(st.session_state.chat_history)
        st.session_state.chat_history.append(
            {"role": "assistant", "content": answer}
        )
        if result["sources"]:
            st.session_state.chat_sources[assistant_idx] = result["sources"]

        st.rerun()

    if st.session_state.chat_history:
        if st.button("Clear chat", key="clear_chat"):
            st.session_state.chat_history = []
            st.session_state.chat_sources = {}
            st.rerun()

# ── Tab 4: Browse ───────────────────────────────────────────────────────────
with tab_browse:
    st.subheader("All documents")

    try:
        docs = db.get_all_documents()
    except Exception as e:
        st.error(f"Error loading documents: {e}")
        docs = []

    if not docs:
        st.info("No documents yet. Upload something in the first tab.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            browse_search = st.text_input(
                "Filter by filename or title", key="browse_search",
            )
        with col2:
            browse_cols = sorted({d["collection"] for d in docs})
            browse_col = st.selectbox(
                "Filter by collection",
                ["all"] + browse_cols, key="browse_col",
            )

        filtered = docs
        if browse_search:
            q = browse_search.lower()
            filtered = [
                d for d in filtered
                if q in d["original_filename"].lower()
                or q in d["title"].lower()
            ]
        if browse_col != "all":
            filtered = [
                d for d in filtered if d["collection"] == browse_col
            ]

        st.caption(f"{len(filtered)} of {len(docs)} chunks")
        st.dataframe(
            filtered,
            width="stretch",
            column_config={
                "id": st.column_config.TextColumn("ID", width="small"),
                "title": st.column_config.TextColumn("Title"),
                "content_type": st.column_config.TextColumn("Type"),
                "original_filename": st.column_config.TextColumn("Filename"),
                "chunk_index": st.column_config.NumberColumn("Chunk"),
                "chunk_total": st.column_config.NumberColumn("Total"),
                "collection": st.column_config.TextColumn("Collection"),
                "created_at": st.column_config.TextColumn("Created"),
            },
        )

        st.divider()
        st.subheader("Delete documents")

        files = sorted({(d["original_filename"], d["collection"]) for d in filtered})
        delete_file = st.selectbox(
            "Delete all chunks of a file",
            files,
            index=None,
            format_func=lambda item: f"{item[1]!r} / {item[0]!r}",
        )
        if st.button("Delete file", type="secondary"):
            if delete_file:
                try:
                    filename, collection = delete_file
                    count = db.delete_by_filename(filename, collection)
                    st.success(f"Deleted {count} chunk(s) of {filename} from {collection}")
                    st.cache_data.clear()
                    st.rerun()
                except Exception as e:
                    st.error(f"Delete error: {e}")

        delete_id = st.text_input("Or delete single chunk by ID")
        if st.button("Delete by ID", type="secondary"):
            if delete_id.strip():
                try:
                    db.delete_document(delete_id.strip())
                    st.success(f"Deleted {delete_id}")
                    st.cache_data.clear()
                    st.rerun()
                except Exception as e:
                    st.error(f"Delete error: {e}")
            else:
                st.warning("Enter a document ID.")

        st.divider()
        st.subheader("Export / Import")

        export_col = st.selectbox(
            "Export collection", browse_cols, key="export_col",
        )
        if st.button("Export as JSON"):
            import json
            with st.spinner("Exporting..."):
                data = db.export_collection(export_col)
            st.download_button(
                f"Download {export_col} ({len(data)} chunks)",
                data=json.dumps(data, ensure_ascii=False, default=str),
                file_name=f"{export_col}.json",
                mime="application/json",
            )

        import_file = st.file_uploader(
            "Import collection from JSON",
            type=["json"], key="import_file",
        )
        if import_file and st.button("Import"):
            import json
            with st.spinner("Importing..."):
                rows = json.loads(import_file.read())
                count = db.import_documents(rows)
            st.success(f"Imported {count} new chunk(s)")
            st.cache_data.clear()
            st.rerun()
