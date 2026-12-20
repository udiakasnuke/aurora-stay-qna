
# Import necessary libraries
from flask import Flask, request, jsonify
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Import RAG utility functions
from rag_utils import retrieve, rag


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

EMBED_MODEL = "HarishMaths/Hotel-Policy-Embedding"
VECTORSTORE_PATH = "faiss_index"
DEFAULT_K = 3


# ---------------------------------------------------------
# Initialize the Flask application
# ---------------------------------------------------------

rag_api = Flask("Aurora Stay API")


# ---------------------------------------------------------
# Load the embedding model
# ---------------------------------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)


# ---------------------------------------------------------
# Load the saved FAISS vector store
# ---------------------------------------------------------

vectorstore = FAISS.load_local(
    VECTORSTORE_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

print(f"Vectors stored: {vectorstore.index.ntotal}")


# ---------------------------------------------------------
# Request validation helper
# ---------------------------------------------------------

def parse_request(with_generation_params=False):
    """
    Reads and validates the JSON body.
    Raises ValueError with a clear message when the input is invalid.
    """
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        raise ValueError("Request body must be JSON.")

    query = str(data.get("query", "")).strip()
    if not query:
        raise ValueError("The 'query' field is required and cannot be empty.")

    k = int(data.get("k", DEFAULT_K))
    if not 1 <= k <= 10:
        raise ValueError("'k' must be between 1 and 10.")

    params = {"query": query, "k": k}

    if with_generation_params:
        params["model_name"] = data.get("model_name", "gpt-4o-mini")
        params["temperature"] = float(data.get("temperature", 0.0))
        params["top_p"] = float(data.get("top_p", 1.0))
        params["max_tokens"] = int(data.get("max_tokens", 512))

    return params


def error_response(message, status_code):
    """Returns a JSON error with the given HTTP status code."""
    return jsonify({"error": message}), status_code


# ---------------------------------------------------------
# Default route
# ---------------------------------------------------------

@rag_api.get("/")
def home():
    """
    Handles GET requests to the root URL.
    """
    return "Welcome to the Aurora Stay RAG API!"


# ---------------------------------------------------------
# Relevant chunks endpoint
# ---------------------------------------------------------

@rag_api.post("/v1/relevant_chunks")
def relevant_chunks():
    """
    Handles POST requests to /v1/relevant_chunks.

    Example request:
    {
        "query": "What is the cancellation policy?",
        "k": 3
    }

    Returns the top-k relevant chunks retrieved from
    the vector store.
    """
    try:
        params = parse_request()

        # Retrieve relevant chunks
        chunks = retrieve(
            query=params["query"],
            k=params["k"],
            vectorstore=vectorstore
        )

        # Return the retrieved chunks
        return jsonify({
            "query": params["query"],
            "k": params["k"],
            "relevant_chunks": chunks
        })

    except ValueError as e:
        return error_response(str(e), 400)
    except Exception as e:
        return error_response(f"Internal error: {e}", 500)


# ---------------------------------------------------------
# Answer with relevant chunks endpoint
# ---------------------------------------------------------

@rag_api.post("/v1/answer_with_relevant_chunks")
def answer_with_relevant_chunks():
    """
    Handles POST requests to /v1/answer_with_relevant_chunks.

    Example request:
    {
        "query": "What is the cancellation policy?",
        "k": 3,
        "model_name": "gpt-4o-mini",
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 512
    }

    Returns both the generated answer and the relevant
    chunks used to generate the answer.
    """
    try:
        params = parse_request(with_generation_params=True)

        # Run the complete RAG pipeline
        answer, chunks = rag(vectorstore=vectorstore, **params)

        # Return answer, chunks, and parameters used
        return jsonify({**params, "relevant_chunks": chunks, "answer": answer})

    except ValueError as e:
        return error_response(str(e), 400)
    except Exception as e:
        return error_response(f"Internal error: {e}", 500)


# ---------------------------------------------------------
# Answer endpoint
# ---------------------------------------------------------

@rag_api.post("/v1/answer")
def answer():
    """
    Handles POST requests to /v1/answer.

    Example request:
    {
        "query": "What is the cancellation policy?",
        "k": 3,
        "model_name": "gpt-4o-mini",
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 512
    }

    Returns only the generated answer.
    """
    try:
        params = parse_request(with_generation_params=True)

        # Run the complete RAG pipeline
        generated_answer, _ = rag(vectorstore=vectorstore, **params)

        # Return only the answer
        return jsonify({"answer": generated_answer})

    except ValueError as e:
        return error_response(str(e), 400)
    except Exception as e:
        return error_response(f"Internal error: {e}", 500)


# ---------------------------------------------------------
# Run the Flask application (local debugging only; Docker uses Gunicorn)
# ---------------------------------------------------------

if __name__ == "__main__":
    rag_api.run(host="0.0.0.0", port=7860, debug=False)
