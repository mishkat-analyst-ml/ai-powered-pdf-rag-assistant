
import fitz
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def extract_pdf_text(pdf_bytes):
    """Extract text from an uploaded PDF."""

    try:
        document = fitz.open(stream=pdf_bytes, filetype="pdf")

        pages = []

        for page in document:
            text = page.get_text("text").strip()

            if text:
                pages.append(text)

        document.close()

        return "\n".join(pages)

    except Exception as error:
        raise ValueError(f"Could not read PDF: {error}")


def split_text(text, chunk_size=1000, overlap=150):
    """Split PDF text into smaller passages."""

    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - overlap

    return chunks


def retrieve_relevant_chunks(question, chunks, top_k=4):
    """Find the most relevant passages using TF-IDF."""

    if not question.strip() or not chunks:
        return []

    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=10000
        )

        document_vectors = vectorizer.fit_transform(chunks)
        question_vector = vectorizer.transform([question])

        scores = cosine_similarity(
            question_vector,
            document_vectors
        ).flatten()

        best_indices = scores.argsort()[::-1][:top_k]

        results = []

        for index in best_indices:
            if scores[index] > 0:
                results.append(chunks[index])

        return results

    except ValueError:
        return []
