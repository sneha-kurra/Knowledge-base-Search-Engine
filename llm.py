from langchain_core.language_models.llms import LLM
from typing import List, Optional
from pydantic import Field
import requests
import json


# ============================================================
# GEMINI LLM
# ============================================================

class GeminiLLM(LLM):

    api_key: str = Field(...)
    model_name: str = Field(
        default="gemini-3.6-flash"
    )
    url: str = None


    def __init__(self, **data):

        super().__init__(**data)

        self.url = (
            "https://generativelanguage.googleapis.com/"
            f"v1beta/models/{self.model_name}:generateContent"
        )


    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None
    ) -> str:

        payload = {
            "contents": [
                {
                    "parts": [
                        {
                            "text": prompt
                        }
                    ]
                }
            ]
        }


        headers = {
            "Content-Type": "application/json",
            "X-goog-api-key": self.api_key
        }


        response = requests.post(
            self.url,
            headers=headers,
            data=json.dumps(payload)
        )


        if response.status_code == 200:

            try:

                return (
                    response
                    .json()
                    ["candidates"]
                    [0]
                    ["content"]
                    ["parts"]
                    [0]
                    ["text"]
                    .strip()
                )

            except (KeyError, IndexError):

                return (
                    "⚠️ Unexpected Gemini response format."
                )

        else:

            return (
                f"❌ Error: "
                f"{response.status_code} - "
                f"{response.text}"
            )


    @property
    def _llm_type(self) -> str:

        return "custom-gemini"


# ============================================================
# GEMINI HELPER
# ============================================================

gemini_model = None


def init_llm(
    api_key: str,
    model_name: str = "gemini-3.6-flash"
):

    """
    Initialize the global Gemini LLM instance.
    """

    global gemini_model

    gemini_model = GeminiLLM(
        api_key=api_key,
        model_name=model_name
    )


def ask_llm(prompt: str) -> str:

    """
    Call Gemini LLM with a prompt and
    return the response text.
    """

    global gemini_model

    if gemini_model is None:

        return (
            "❌ LLM not initialized. "
            "Call init_llm(api_key) first."
        )

    return gemini_model(prompt)


# ============================================================
# LLM-BASED QUERY UNDERSTANDING
# ============================================================

def understand_query(question: str) -> str:

    """
    Use Gemini to understand the user's question
    and create a better search query for the
    uploaded PDF.

    IMPORTANT:

    This function does NOT answer the question.

    It only understands the user's information need
    and creates a search-oriented query for:

        E5 Embeddings
              ↓
           ChromaDB
    """


    # ========================================================
    # PROMPT
    # ========================================================

    prompt = f"""
You are a query-understanding component inside a
PDF knowledge-base RAG system.

Your task is NOT to answer the user's question.

Your task is to understand what information the user
is looking for and create a concise search query that
will help retrieve the correct information from the
uploaded PDF.

The search query will later be converted into an
embedding using the E5 embedding model and searched
against ChromaDB.

IMPORTANT RULES:

1. Understand the meaning of the user's question.

2. Preserve important information from the question.

3. Preserve names, technologies, skills, projects,
   organizations, dates, and other important entities.

4. Do NOT invent information.

5. Do NOT answer the question.

6. Do NOT include explanations.

7. Return ONLY the improved search query.

8. Keep the search query concise.

Examples:

User question:
What is the applicant name?

Improved search query:
applicant candidate name


User question:
Who is the person described in this document?

Improved search query:
candidate person identity name


User question:
What technical skills does the candidate have?

Improved search query:
candidate technical skills


User question:
Tell me about the candidate's project experience.

Improved search query:
candidate projects project experience


User question:
What is the candidate's educational background?

Improved search query:
candidate education academic background


User question:
Where did the candidate study?

Improved search query:
candidate university college education


User question:
Can you tell me about the person's work experience?

Improved search query:
candidate work experience employment


User question:
What programming languages does the candidate know?

Improved search query:
candidate programming languages


User question:
What AI projects has the candidate worked on?

Improved search query:
candidate AI projects artificial intelligence projects


USER QUESTION:
{question}


IMPROVED SEARCH QUERY:
"""


    # ========================================================
    # CALL GEMINI
    # ========================================================

    try:

        result = ask_llm(
            prompt
        )


        # ====================================================
        # CHECK EMPTY RESPONSE
        # ====================================================

        if not result:

            print(
                "[WARNING] "
                "Empty query-understanding response."
            )

            return question


        result = result.strip()


        # ====================================================
        # REMOVE QUOTATION MARKS
        # ====================================================

        result = result.strip(
            '"'
        ).strip(
            "'"
        )


        # ====================================================
        # REMOVE COMMON PREFIXES
        # ====================================================

        prefixes = [
            "Search query:",
            "Improved search query:",
            "Query:",
            "Improved Query:"
        ]


        for prefix in prefixes:

            if result.lower().startswith(
                prefix.lower()
            ):

                result = result[
                    len(prefix):
                ].strip()


        # ====================================================
        # FALLBACK IF RESULT IS EMPTY
        # ====================================================

        if not result:

            return question


        # ====================================================
        # LOGGING
        # ====================================================

        print(
            f"[INFO] Original question: "
            f"{question}"
        )

        print(
            f"[INFO] Improved search query: "
            f"{result}"
        )


        # ====================================================
        # RETURN IMPROVED QUERY
        # ====================================================

        return result


    except Exception as e:

        print(
            f"[ERROR] Query understanding error: "
            f"{str(e)}"
        )


        # ====================================================
        # SAFE FALLBACK
        # ====================================================

        # If Gemini query understanding fails,
        # use the original question so the RAG
        # pipeline can still work.

        return question