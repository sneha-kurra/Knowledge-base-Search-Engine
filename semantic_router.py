import numpy as np

from langchain_huggingface import HuggingFaceEmbeddings


# ============================================================
# E5 EMBEDDING MODEL
# ============================================================

embeddings = HuggingFaceEmbeddings(
    model_name="intfloat/e5-base-v2"
)


# ============================================================
# PDF INTENT EXAMPLES
# ============================================================

PDF_EXAMPLES = [

    "What does the uploaded PDF say about this topic?",

    "What information is mentioned in the document?",

    "According to the uploaded document, what is the answer?",

    "Explain the information provided in the PDF.",

    "What does the document say?",

    "What is mentioned in the uploaded file?",

    "Summarize the uploaded document.",

    "What projects are mentioned in the document?",

    "What skills are mentioned in the resume?",

    "What is the applicant's name?",

    "What is the candidate's education?",

    "What is the candidate's work experience?",

    "Tell me about the candidate's background.",

    "What technologies does the candidate know?",

    "What projects did the candidate work on?"

]


# ============================================================
# WEB INTENT EXAMPLES
# ============================================================

WEB_EXAMPLES = [

    "What is the latest AI news?",

    "What are the latest developments in artificial intelligence?",

    "What happened recently in AI?",

    "What are the current AI trends?",

    "What is happening in the AI industry today?",

    "What is the current version of Python?",

    "Who is the current CEO of OpenAI?",

    "What are the latest developments in RAG?",

    "What are the current technology trends?",

    "What technologies are currently in demand?",

    "What are the latest machine learning developments?",

    "What is happening in the technology industry now?"

]


# ============================================================
# CREATE EXAMPLE EMBEDDINGS
# ============================================================

PDF_VECTORS = embeddings.embed_documents(
    PDF_EXAMPLES
)

WEB_VECTORS = embeddings.embed_documents(
    WEB_EXAMPLES
)


# ============================================================
# COSINE SIMILARITY
# ============================================================

def cosine_similarity(
    vector_a,
    vector_b
):

    vector_a = np.array(
        vector_a
    )

    vector_b = np.array(
        vector_b
    )

    denominator = (
        np.linalg.norm(vector_a)
        *
        np.linalg.norm(vector_b)
    )

    if denominator == 0:

        return 0.0

    return float(
        np.dot(
            vector_a,
            vector_b
        )
        /
        denominator
    )


# ============================================================
# SEMANTIC ROUTER
# ============================================================

def route_question(
    question: str
) -> str:

    """
    Decide whether the question should use:

        pdf
        web

    Uses E5 semantic similarity instead of
    keyword/phrase matching.
    """

    if not question or not question.strip():

        return "web"


    # --------------------------------------------------------
    # Convert user question into E5 embedding
    # --------------------------------------------------------

    question_vector = embeddings.embed_query(
        question
    )


    # --------------------------------------------------------
    # Compare with PDF examples
    # --------------------------------------------------------

    pdf_scores = [

        cosine_similarity(
            question_vector,
            vector
        )

        for vector in PDF_VECTORS

    ]


    # --------------------------------------------------------
    # Compare with WEB examples
    # --------------------------------------------------------

    web_scores = [

        cosine_similarity(
            question_vector,
            vector
        )

        for vector in WEB_VECTORS

    ]


    # --------------------------------------------------------
    # Best similarity score
    # --------------------------------------------------------

    pdf_score = max(
        pdf_scores
    )

    web_score = max(
        web_scores
    )


    # --------------------------------------------------------
    # Confidence threshold
    # --------------------------------------------------------

    threshold = 0.70


    print(
        f"[ROUTER] Question: {question}"
    )

    print(
        f"[ROUTER] PDF score: {pdf_score:.4f}"
    )

    print(
        f"[ROUTER] WEB score: {web_score:.4f}"
    )


    # --------------------------------------------------------
    # If neither route is confident
    # --------------------------------------------------------

    if (
        pdf_score < threshold
        and
        web_score < threshold
    ):

        print(
            "[ROUTER] Low confidence."
        )

        return "web"


    # --------------------------------------------------------
    # Select highest score
    # --------------------------------------------------------

    if pdf_score >= web_score:

        print(
            "[ROUTER] Selected route: PDF"
        )

        return "pdf"


    else:

        print(
            "[ROUTER] Selected route: WEB"
        )

        return "web"