import streamlit as st
import pandas as pd

from src.rag_pipeline import ask_question

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="Ontology Knowledge Assistant",
    page_icon="🧠",
    layout="wide"
)

# =====================================
# SIDEBAR
# =====================================

st.sidebar.title("System Information")

st.sidebar.metric(
    "Embedding Model",
    "MiniLM-L6-v2"
)

st.sidebar.metric(
    "Vector Database",
    "FAISS"
)

st.sidebar.metric(
    "LLM",
    "Mistral"
)

st.sidebar.metric(
    "Retrieval Top-K",
    "5"
)

# =====================================
# LOAD EVALUATION RESULTS
# =====================================

try:

    df_eval = pd.read_csv(
        "evaluation_results.csv"
    )

    st.sidebar.success(
        "Evaluation Loaded"
    )

except:

    df_eval = None

# =====================================
# MAIN TITLE
# =====================================

st.title(
    "🧠 Ontology Knowledge Assistant"
)

st.markdown(
"""
Ask questions about ontology concepts,
ontology engineering, classes,
instances, relationships, and knowledge representation.
"""
)

# =====================================
# CHAT HISTORY
# =====================================

if "messages" not in st.session_state:

    st.session_state.messages = []

# =====================================
# DISPLAY HISTORY
# =====================================

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )

# =====================================
# USER INPUT
# =====================================

query = st.chat_input(
    "Ask a question..."
)

# =====================================
# HANDLE QUERY
# =====================================

if query:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": query
        }
    )

    with st.chat_message("user"):

        st.markdown(query)

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching ontology knowledge base..."
        ):

            answer, docs = ask_question(
                query
            )

        st.markdown(answer)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )

        st.divider()

        st.subheader("📚 Sources")

        for idx, doc in enumerate(
            docs,
            start=1
        ):

            source = doc.metadata.get(
                "source",
                "Unknown"
            )

            page = doc.metadata.get(
                "page",
                "N/A"
            )

            with st.expander(
                f"Source {idx} | Page {page}"
            ):

                st.write(
                    f"Document: {source}"
                )

                st.write(
                    doc.page_content[:1200]
                )

# =====================================
# EVALUATION DASHBOARD
# =====================================

st.divider()

st.header(
    "📊 Evaluation Dashboard"
)

if df_eval is not None:

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Average BLEU",
        round(
            df_eval["BLEU"].mean(),
            3
        )
    )

    col2.metric(
        "Semantic Similarity",
        round(
            df_eval[
                "Semantic_Similarity"
            ].mean(),
            3
        )
    )

    col3.metric(
        "Avg Retrieval Time",
        round(
            df_eval[
                "Retrieval_Time"
            ].mean(),
            3
        )
    )

    st.dataframe(
        df_eval,
        use_container_width=True
    )

else:

    st.warning(
        "Run evaluation.py first."
    )


import matplotlib.pyplot as plt

if df_eval is not None:

    fig, ax = plt.subplots()

    ax.plot(
        df_eval["Retrieval_Time"],
        label="Retrieval"
    )

    ax.plot(
        df_eval["Generation_Time"],
        label="Generation"
    )

    ax.legend()

    st.pyplot(fig)