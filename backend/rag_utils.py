
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 3, vectorstore=None) -> list[str]:
    # Fetch extra candidates, then drop exact duplicates.
    # The property matrix is repeated in three PDFs, so without this step the
    # same table piece can fill every top-k slot and push out the row we need.
    candidates = vectorstore.similarity_search(query, k=k * 4)

    results, seen = [], set()
    for r in candidates:
        text = r.page_content.strip()
        if text not in seen:
            seen.add(text)
            results.append(r)
        if len(results) == k:
            break

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
# (identical to the prompt evaluated in the notebook)
def generate(query, retrieved_chunks, model) -> str:

    # Join the retrieved chunks into one clearly separated context block
    # (passing the raw Python list would show "\n" escapes and brackets to the LLM)
    context = "\n\n---\n\n".join(retrieved_chunks)

    prompt = f"""
    You are the AuroraStay Hotels Policy Assistant. You help front-desk and guest-service
    staff answer guest questions using ONLY the AuroraStay policy excerpts provided below.

    Staff Question:
    {query}

    Retrieved Policy Information:
    {context}

    Rules:
    1. Use only information explicitly stated in the retrieved policy information.
       Do not use outside knowledge, assumptions, or general hotel-industry practice.
    2. Answer the specific question in the first sentence, then add the supporting details.
    3. Include every detail needed for a complete answer: exact amounts, units
       (per night, per stay, per person), caps, times in local property time,
       deadlines, and rate-plan names.
    4. Include the conditions, exceptions, approvals, and verification steps that the
       policy attaches to the answer (for example "subject to availability",
       "manager approval", or "verify the live property profile").
    5. When the question names a property (for example ASH-CHI Loop), use only that
       property's information. Never transfer a fee or rule from one property to another.
    6. If the question has several parts (for example a fee AND a refund), answer every part.
    7. Do not include policies, properties, or details that were not asked about.
    8. Do not invent fees, times, amenities, properties, or exceptions. If a property or
       amenity is not covered by the retrieved information, say so clearly and advise
       staff to check the live property profile or contact the property.
    9. If the retrieved information is not sufficient to answer, reply exactly:
       "The available policy documents do not contain enough information to answer this question."
    10. If the retrieved sources conflict, state the conflict instead of choosing one.
    11. Keep the answer concise (normally 2 to 5 sentences), factual, and easy for staff
        to relay to a guest.

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 3,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model (credentials come from environment variables / Codespace secrets)
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k, vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
