"""Streamlit chatbot for a simple AI drug information assistant."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI


APP_DIR = Path(__file__).parent
WORKSPACE_DIR = APP_DIR.parent
DATA_DIR = APP_DIR / "data" / "drug_notes"
MODEL_NAME = "deepseek-chat"
APP_TITLE = "Dr. Reddy's MedInfo Assistant"
COPYABLE_QUESTIONS = [
    "Can metformin be taken with ibuprofen?",
    "What should a patient know about warfarin?",
    "What are common side effects of atorvastatin?",
    "Who should avoid amoxicillin?",
]


def render_page_styles() -> None:
    """Apply compact page styling for the demo layout.

    Args:
        None.

    Returns:
        None.
    """

    st.markdown(
        """
<style>
    .block-container {
        padding-top: 1.25rem;
    }

    section[data-testid="stSidebar"] > div {
        padding-top: 0.25rem !important;
    }

    [data-testid="stSidebarContent"],
    [data-testid="stSidebarUserContent"] {
        padding-top: 0 !important;
        margin-top: 0 !important;
    }

    [data-testid="stSidebar"] .element-container {
        margin-bottom: 0.25rem !important;
    }

    [data-testid="stSidebar"] h1 {
        font-size: 1.18rem;
        margin-top: 0 !important;
        margin-bottom: 0 !important;
        padding-top: 0 !important;
    }

    [data-testid="stSidebar"] h3 {
        font-size: 0.95rem;
        margin-top: 0.25rem !important;
        margin-bottom: 0.1rem !important;
    }

    [data-testid="stSidebar"] pre {
        white-space: pre-wrap;
        padding: 0.4rem 0.55rem;
        margin-bottom: 0.35rem;
    }

    [data-testid="stSidebar"] code {
        font-size: 0.68rem;
        line-height: 1.25;
    }

    [data-testid="stSidebar"] .copy-question-label {
        color: #555;
        font-size: 0.75rem;
        font-weight: 600;
        margin: 0.25rem 0 0.05rem;
    }

    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        margin-bottom: 0.1rem !important;
        padding-bottom: 0 !important;
    }

    [data-testid="stSidebar"] [role="radiogroup"] {
        gap: 0;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label {
        padding-top: 0.05rem;
        padding-bottom: 0.05rem;
    }

    [data-testid="stSidebar"] div[data-testid="stCodeBlock"] button {
        opacity: 1 !important;
        visibility: visible !important;
    }
</style>
""",
        unsafe_allow_html=True,
    )


@dataclass(frozen=True)
class DrugNote:
    """Represent one local drug information note.

    Args:
        title (str): Human-readable drug or topic title.
        source (str): Source label displayed in the chatbot response.
        content (str): Markdown text used as retrieval context.

    Returns:
        DrugNote: Immutable note object containing searchable context.
    """

    title: str
    source: str
    content: str


def load_environment() -> None:
    """Load environment variables from the workspace .env file.

    Args:
        None.

    Returns:
        None.
    """

    load_dotenv(WORKSPACE_DIR / ".env")


def load_drug_notes(data_dir: Path) -> list[DrugNote]:
    """Load local drug notes from markdown files.

    Args:
        data_dir (Path): Directory containing demo markdown drug notes.

    Returns:
        list[DrugNote]: Drug notes parsed from the available files.
    """

    notes: list[DrugNote] = []
    if not data_dir.exists():
        return notes

    for path in sorted(data_dir.glob("*.md")):
        content = path.read_text(encoding="utf-8").strip()
        title = path.stem.replace("_", " ").title()
        source = f"Local demo note: {path.name}"
        notes.append(DrugNote(title=title, source=source, content=content))

    return notes


def tokenize(text: str) -> set[str]:
    """Convert text into lowercase search tokens.

    Args:
        text (str): Free-text query or document content.

    Returns:
        set[str]: Unique searchable tokens with short words removed.
    """

    return {token for token in re.findall(r"[a-zA-Z][a-zA-Z0-9-]+", text.lower()) if len(token) > 2}


def retrieve_context(question: str, notes: list[DrugNote], limit: int = 3) -> list[DrugNote]:
    """Find the most relevant local drug notes for a question.

    Args:
        question (str): User's medicine-related question.
        notes (list[DrugNote]): Available local drug notes.
        limit (int): Maximum number of notes to return.

    Returns:
        list[DrugNote]: Highest-scoring notes based on token overlap.
    """

    query_tokens = tokenize(question)
    scored_notes: list[tuple[int, DrugNote]] = []

    for note in notes:
        note_tokens = tokenize(f"{note.title}\n{note.content}")
        score = len(query_tokens & note_tokens)
        if score > 0:
            scored_notes.append((score, note))

    scored_notes.sort(key=lambda item: item[0], reverse=True)
    return [note for _, note in scored_notes[:limit]]


def build_context_block(notes: list[DrugNote]) -> str:
    """Format retrieved notes for the model prompt.

    Args:
        notes (list[DrugNote]): Drug notes selected by retrieval.

    Returns:
        str: Combined context block with source labels.
    """

    if not notes:
        return "No local demo notes matched this question."

    sections = []
    for note in notes:
        sections.append(f"Source: {note.source}\nTitle: {note.title}\n{note.content}")

    return "\n\n---\n\n".join(sections)


def get_ai_client() -> OpenAI:
    """Create the configured AI API client.

    Args:
        None.

    Returns:
        OpenAI: OpenAI-compatible client configured for this demo.
    """

    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        st.error("Missing API key in the workspace .env file.")
        st.stop()

    return OpenAI(api_key=api_key, base_url="https://api.deepseek.com")


def answer_question(client: OpenAI, question: str, context: str) -> str:
    """Generate a structured drug information answer.

    Args:
        client (OpenAI): Configured AI API client.
        question (str): User's drug information question.
        context (str): Retrieved local drug information context.

    Returns:
        str: Model-generated answer formatted for the chat UI.
    """

    system_prompt = """
You are a careful Dr. Reddy's medical information assistant for demo use.
Use the provided local context when relevant. If context is insufficient, say so clearly.
Do not invent citations, clinical trial names, label sections, or exact dosing instructions.
Keep answers practical, concise, and safety-focused.

Always respond with these sections:
1. Short answer
2. Risk level
3. Explanation
4. What to check before use
5. Reference-style notes
6. Safety disclaimer
""".strip()

    user_prompt = f"""
Local context:
{context}

User question:
{question}
""".strip()

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )

    return response.choices[0].message.content or "No response generated."


def render_sidebar(notes: list[DrugNote]) -> str:
    """Render demo instructions and available knowledge sources.

    Args:
        notes (list[DrugNote]): Local notes loaded for lightweight retrieval.

    Returns:
        str: Selected app page name.
    """

    st.sidebar.title("Dr. Reddy's Labs")
    st.sidebar.caption("Medical information demo suite")
    page = st.sidebar.radio("Page", ["Assistant", "How to use"])
    st.sidebar.markdown("### Demo Questions")
    st.sidebar.caption("Copy any question below and paste it into the chat.")
    for index, question in enumerate(COPYABLE_QUESTIONS, start=1):
        st.sidebar.markdown(
            f'<div class="copy-question-label">📋 Question {index}</div>',
            unsafe_allow_html=True,
        )
        st.sidebar.code(question, language=None)
    st.sidebar.markdown("### Local demo sources")
    for note in notes:
        st.sidebar.write(f"- {note.title}")
    return page


def render_how_to_use() -> None:
    """Render the instructions page for the medical information assistant.

    Args:
        None.

    Returns:
        None.
    """

    st.title(f"{APP_TITLE} - How to Use")
    st.markdown(
        """
This demo shows how medical, pharmacy, or field teams can ask medicine questions and receive a structured, safety-focused response.

How to demo it:
1. Open the Assistant page.
2. Copy one of the demo questions from the left sidebar.
3. Show the structured answer: short answer, risk level, explanation, checks, references, and disclaimer.
4. Expand the retrieved context to show that the response used local product-style notes.

Best positioning: faster access to consistent medical information for internal support teams.
"""
    )


def render_assistant(notes: list[DrugNote]) -> None:
    """Render the chat assistant page.

    Args:
        notes (list[DrugNote]): Local notes loaded for lightweight retrieval.

    Returns:
        None.
    """

    st.title(APP_TITLE)
    st.caption("Ask about medicine interactions, side effects, precautions, or counseling points.")

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Hi, I can help answer medicine questions using local demo drug notes.",
            }
        ]

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask a drug information question...")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    matched_notes = retrieve_context(question, notes)
    context = build_context_block(matched_notes)

    with st.chat_message("assistant"):
        with st.spinner("Checking local notes and generating answer..."):
            client = get_ai_client()
            answer = answer_question(client, question, context)
            st.markdown(answer)

            if matched_notes:
                with st.expander("Retrieved demo context"):
                    for note in matched_notes:
                        st.markdown(f"**{note.title}**")
                        st.caption(note.source)

    st.session_state.messages.append({"role": "assistant", "content": answer})


def main() -> None:
    """Run the Streamlit drug information assistant.

    Args:
        None.

    Returns:
        None.
    """

    load_environment()
    st.set_page_config(page_title=APP_TITLE, page_icon=":pill:", layout="wide")
    render_page_styles()

    notes = load_drug_notes(DATA_DIR)
    page = render_sidebar(notes)

    if page == "How to use":
        render_how_to_use()
    else:
        render_assistant(notes)


if __name__ == "__main__":
    main()
