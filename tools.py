# ============================================================
# TOOLS
# ============================================================

from ddgs import DDGS


# ============================================================
# PDF SEARCH TOOL
# ============================================================

def search_pdf(
    question: str,
    qa_chain
) -> str:

    """
    PDF Search Tool

    Uses the existing ChromaDB + E5 RAG chain
    to answer questions from the uploaded PDF.
    """

    try:

        if qa_chain is None:

            return "PDF search is not available."

        answer = qa_chain.run(
            question
        )

        return answer

    except Exception as e:

        return f"PDF search error: {str(e)}"


# ============================================================
# WEB SEARCH TOOL
# ============================================================

def search_web(
    query: str,
    max_results: int = 5
) -> str:

    """
    Web Search Tool

    Searches the internet using DDGS.
    """

    try:

        results = DDGS().text(
            query,
            max_results=max_results
        )

        if not results:

            return "No web search results found."

        formatted_results = []

        for i, result in enumerate(
            results,
            start=1
        ):

            title = result.get(
                "title",
                "No title"
            )

            body = result.get(
                "body",
                "No description"
            )

            url = result.get(
                "href",
                ""
            )

            formatted_results.append(
                f"{i}. {title}\n"
                f"{body}\n"
                f"Source: {url}"
            )

        return "\n\n".join(
            formatted_results
        )

    except Exception as e:

        return f"Web search error: {str(e)}"