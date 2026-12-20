
import os
import re
import requests
import streamlit as st


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

# The backend address can be overridden with an environment variable
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:7860")


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="AuroraStay Policy Assistant",
    page_icon="🏨",
    layout="wide"
)


# ---------------------------------------------------------
# Sidebar  -  Model parameters
# ---------------------------------------------------------

with st.sidebar:

    st.header("⚙️ Parameters")

    k = st.slider(
        "k (chunks to retrieve)",
        min_value=1,
        max_value=10,
        value=3,
        help="Number of relevant chunks fetched from the vector store."
    )

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.1,
        help="Higher values make the output more creative; lower values make it more focused."
    )

    max_tokens = st.slider(
        "Max tokens",
        min_value=64,
        max_value=2048,
        value=512,
        step=64,
        help="Maximum number of tokens in the generated answer."
    )

    st.caption("Internal POC. Always verify fees and exceptions against the live property profile.")


# ---------------------------------------------------------
# Main area
# ---------------------------------------------------------

st.title("🏨 AuroraStay Policy Assistant")
st.write(
    "Ask a question about AuroraStay booking terms, cancellations, refunds, "
    "additional charges, rooms and amenities, or guest conduct."
)


# ---------------------------------------------------------
# Response type selection (two options only)
# ---------------------------------------------------------

response_type = st.radio(
    "Response mode",
    ["Answer only", "Answer + Relevant Chunks"],
    horizontal=True
)


# ---------------------------------------------------------
# Query input
# ---------------------------------------------------------

query = st.text_input(
    "Your question",
    placeholder="e.g., What is the pet fee for a non-service dog at ASH-CHI Loop?"
)


def source_name(chunk: str) -> str:
    """Extracts the PDF file name from a chunk's metadata text."""
    match = re.search(r"([\w\-]+\.pdf)", chunk)
    return match.group(1) if match else "unknown source"


# ---------------------------------------------------------
# Submit
# ---------------------------------------------------------

if st.button("Submit", type="primary"):

    if not query.strip():
        st.warning("Please enter a question.")

    else:

        # Pick endpoint
        if response_type == "Answer only":
            endpoint = "/v1/answer"
        else:
            endpoint = "/v1/answer_with_relevant_chunks"

        # Build request payload with parameters
        payload = {
            "query": query,
            "k": k,
            "temperature": temperature,
            "max_tokens": max_tokens
        }

        try:
            with st.spinner("Searching the policy documents…"):
                response = requests.post(
                    f"{BACKEND_URL}{endpoint}",
                    json=payload,
                    timeout=180
                )

            if response.status_code == 200:

                result = response.json()

                st.subheader("Answer")
                st.write(result["answer"])

                # -- Answer + Relevant Chunks -------------------
                if response_type != "Answer only":

                    st.subheader("Supporting Policy Excerpts")
                    for i, chunk in enumerate(result["relevant_chunks"], start=1):
                        with st.expander(f"Chunk {i} · {source_name(chunk)}"):
                            st.markdown(chunk)

            else:
                try:
                    detail = response.json().get("error", "")
                except ValueError:
                    detail = ""
                st.error(
                    f"Unable to get a response from the RAG API. "
                    f"Status code: {response.status_code}. {detail}"
                )

        except requests.exceptions.RequestException:
            st.error(
                "Unable to connect to the RAG API. "
                "Please make sure the backend service is running."
            )
