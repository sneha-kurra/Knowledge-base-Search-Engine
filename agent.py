from ddgs import DDGS


# ============================================================
# AGENT DECISION
# ============================================================

def decide_action(question: str) -> str:
    """
    Decide which source should be used for the question.

    Returns:
        "pdf"    -> Search uploaded PDFs
        "web"    -> Search the internet
        "both"   -> Needs PDF + web information
        "direct" -> Ask Gemini directly
    """

    question_lower = question.lower().strip()


    # ========================================================
    # 1. PDF QUESTIONS
    # ========================================================

    pdf_phrases = [
        "my resume",
        "my cv",
        "my projects",
        "my technical skills",
        "my skills",
        "my education",
        "my experience",
        "my qualifications",
        "my background",
        "my achievements",
        "my certifications",

        "according to my resume",
        "according to my cv",
        "according to my pdf",
        "according to the document",

        "in my resume",
        "in my cv",
        "in my pdf",
        "in the uploaded document",

        "what does my resume say",
        "what is mentioned in my resume",
        "what projects are mentioned",
        "what skills are mentioned in my resume",
    ]


    # If question clearly refers to user's document,
    # use PDF RAG.
    for phrase in pdf_phrases:

        if phrase in question_lower:

            # But if it also asks for current information,
            # we may need both sources.
            current_words = [
                "2026",
                "2027",
                "latest",
                "current",
                "recent",
                "today",
                "now",
                "currently",
            ]

            for word in current_words:

                if word in question_lower:
                    return "both"

            return "pdf"


    # ========================================================
    # 2. BOTH PDF + WEB
    # ========================================================

    # These questions compare the user's information
    # with current external information.

    comparison_phrases = [
        "based on my resume",
        "based on my cv",
        "based on my skills",
        "based on my experience",
        "what should i learn",
        "what skills should i learn",
        "what am i missing",
        "what skills am i missing",
        "what should i improve",
        "what should i improve in my resume",
    ]


    current_words = [
        "2026",
        "2027",
        "latest",
        "current",
        "recent",
        "today",
        "currently",
        "in demand",
        "job market",
    ]


    has_comparison = any(
        phrase in question_lower
        for phrase in comparison_phrases
    )

    has_current = any(
        word in question_lower
        for word in current_words
    )


    if has_comparison and has_current:
        return "both"


    # ========================================================
    # 3. WEB QUESTIONS
    # ========================================================

    web_phrases = [
        "latest",
        "current",
        "today",
        "recent",
        "news",
        "2026",
        "2027",
        "trending",
        "currently",
        "recent developments",
        "current trends",
        "current job market",
        "job market",
        "in demand",
        "what should i learn",
        "what skills should i learn",
        "skills should i learn",
        "new technology",
    ]


    for phrase in web_phrases:

        if phrase in question_lower:
            return "web"


    # ========================================================
    # 4. DIRECT GEMINI
    # ========================================================

    return "direct"


# ============================================================
# WEB SEARCH TOOL
# ============================================================

def web_search(query: str, max_results: int = 5) -> str:
    """
    Search the internet using DDGS.

    Returns search results as text.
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