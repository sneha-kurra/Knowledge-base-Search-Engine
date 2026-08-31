from ddgs import DDGS
from llm import ask_llm


# ============================================================
# LLM-BASED SEMANTIC INTENT ROUTER
# ============================================================

def decide_action(question: str, has_uploaded_pdf: bool = True) -> str:
    """
    Use Gemini to understand the meaning and intent of the
    user's question and decide which source should be used.

    Routes:

        pdf
            Information should come from the uploaded PDF.

        web
            Information should come from the internet.

        both
            Requires both the uploaded PDF and web information.

        direct
            General question that can be answered directly
            by Gemini.
    """

    # --------------------------------------------------------
    # Tell Gemini whether a PDF is currently available
    # --------------------------------------------------------

    if has_uploaded_pdf:

        document_status = """
An uploaded PDF/document IS currently available.

Therefore, if the user's question is asking about a person,
candidate, applicant, resume, CV, education, skills, projects,
experience, qualifications, certifications, or other information
that could be contained in the uploaded document, choose PDF.

The user does NOT need to explicitly say "my resume" or "PDF".
You must understand the meaning of the question.
"""

    else:

        document_status = """
No uploaded PDF/document is currently available.

Therefore, do not choose PDF.
"""


    # ========================================================
    # ROUTER PROMPT
    # ========================================================

    router_prompt = f"""
You are an intelligent semantic intent router for a
PDF knowledge assistant.

Your job is ONLY to classify the user's question.

Do NOT answer the question.

Understand the meaning, intent, and context of the
complete question.

{document_status}


============================================================
AVAILABLE ROUTES
============================================================

1. PDF

Choose PDF when the answer should come from the
uploaded PDF/document.

The user does NOT have to mention "PDF", "resume",
"CV", or "document" explicitly.

Understand the meaning.

Examples:

"What is the applicant's name?"
→ PDF

"Who is the candidate?"
→ PDF

"Who is this person?"
→ PDF

"Tell me about the person mentioned here."
→ PDF

"What is the candidate's educational background?"
→ PDF

"What technical skills does the candidate have?"
→ PDF

"What projects has the candidate worked on?"
→ PDF

"Where did the candidate study?"
→ PDF

"What certifications does the candidate have?"
→ PDF


============================================================
2. WEB
============================================================

Choose WEB when the user needs information from
the current/external internet.

Examples:

"What are the latest AI trends?"
→ WEB

"What AI skills are currently in demand?"
→ WEB

"What is the latest AI news?"
→ WEB

"What are companies looking for in AI engineers in 2026?"
→ WEB

"What are the current AI job market trends?"
→ WEB


============================================================
3. BOTH
============================================================

Choose BOTH when the question requires:

1. information from the uploaded PDF

AND

2. current/external web information.

Examples:

"Based on my resume, what skills should I learn for AI jobs in 2026?"
→ BOTH

"Compare my resume with current AI job requirements."
→ BOTH

"Based on my experience, what skills are currently in demand?"
→ BOTH

"What skills am I missing for current AI jobs?"
→ BOTH


============================================================
4. DIRECT
============================================================

Choose DIRECT when the question is a general knowledge
question that does not require the uploaded PDF and
does not require current web information.

Examples:

"What is machine learning?"
→ DIRECT

"What is RAG?"
→ DIRECT

"What is an embedding?"
→ DIRECT

"Explain transformers."
→ DIRECT


============================================================
IMPORTANT DECISION RULES
============================================================

RULE 1:
If an uploaded PDF is available and the question asks
about information about the candidate/person/document,
choose PDF.

RULE 2:
The user does NOT need to use words such as:
"resume", "CV", "PDF", or "document".

For example:

"Who is the candidate?"
must be classified as PDF.

"What is the applicant name?"
must be classified as PDF.

RULE 3:
If the question needs both the uploaded document
and current information, choose BOTH.

RULE 4:
If the question asks for latest, current, recent,
today's, or 2026/2027 external information,
consider WEB.

RULE 5:
If the question is purely general knowledge,
choose DIRECT.

RULE 6:
Do not classify based only on individual keywords.
Understand the complete meaning of the question.

RULE 7:
Return ONLY one word.

Allowed outputs:

PDF
WEB
BOTH
DIRECT


============================================================
USER QUESTION
============================================================

{question}

============================================================
YOUR OUTPUT
============================================================

Return ONLY:

PDF

or

WEB

or

BOTH

or

DIRECT
"""


    # ========================================================
    # CALL GEMINI
    # ========================================================

    try:

        result = ask_llm(
            router_prompt
        )


        # ----------------------------------------------------
        # Empty response
        # ----------------------------------------------------

        if not result:

            print(
                "[WARNING] Empty LLM router response."
            )

            return "direct"


        result = result.strip().upper()


        print(
            f"[INFO] LLM router response: {result}"
        )


        # ====================================================
        # EXACT MATCH
        # ====================================================

        if result == "PDF":

            return "pdf"


        if result == "WEB":

            return "web"


        if result == "BOTH":

            return "both"


        if result == "DIRECT":

            return "direct"


        # ====================================================
        # HANDLE EXTRA TEXT FROM GEMINI
        # ====================================================

        # Check BOTH first because BOTH contains
        # both PDF and WEB concepts.

        if "BOTH" in result:

            return "both"


        if "PDF" in result:

            return "pdf"


        if "WEB" in result:

            return "web"


        if "DIRECT" in result:

            return "direct"


        # ====================================================
        # SAFE FALLBACK
        # ====================================================

        print(
            "[WARNING] Unknown router response."
        )

        return "direct"


    except Exception as e:

        print(
            f"[ERROR] LLM router error: {str(e)}"
        )

        return "direct"



# ============================================================
# WEB SEARCH TOOL
# ============================================================

def web_search(
    query: str,
    max_results: int = 5
) -> str:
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