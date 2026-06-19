"""Streamlit dashboard for AI adverse event detection."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI


APP_DIR = Path(__file__).parent
WORKSPACE_DIR = APP_DIR.parent
SAMPLE_CASES_PATH = APP_DIR / "sample_cases.csv"
MODEL_NAME = "deepseek-chat"
APP_TITLE = "Dr. Reddy's Safety Signal Monitor"
COPYABLE_CASES = [
    "After taking CardioX last night, I felt severe dizziness, developed a rash, and had trouble breathing.",
    "I started PainAway tablets yesterday and now have mild nausea, but it went away after lunch.",
    "My father took GlucoBalance and became confused with sweating and shaking. We checked his sugar and it was very low.",
    "Two days after starting Antibiotix, I had watery diarrhea all day with strong stomach cramps.",
    "After my second dose of NeuroCalm, I felt extremely sleepy and could not drive safely.",
]


def render_page_styles() -> None:
    """Apply compact sidebar styling for demo case examples.

    Args:
        None.

    Returns:
        None.
    """

    st.markdown(
        """
<style>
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
        margin-top: 0.35rem !important;
        margin-bottom: 0.1rem !important;
    }

    [data-testid="stSidebar"] pre {
        white-space: pre-wrap;
        padding: 0.4rem 0.55rem;
        margin-bottom: 0.35rem;
    }

    [data-testid="stSidebar"] code {
        font-size: 0.66rem;
        line-height: 1.2;
    }

    [data-testid="stSidebar"] .copy-case-label {
        color: #555;
        font-size: 0.74rem;
        font-weight: 600;
        margin: 0.25rem 0 0.05rem;
    }

    [data-testid="stSidebar"] div[data-testid="stCodeBlock"] button {
        opacity: 1 !important;
        visibility: visible !important;
    }
</style>
""",
        unsafe_allow_html=True,
    )


def load_environment() -> None:
    """Load environment variables from the workspace .env file.

    Args:
        None.

    Returns:
        None.
    """

    load_dotenv(WORKSPACE_DIR / ".env")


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


def extract_json(text: str) -> dict[str, Any]:
    """Parse a JSON object from a model response.

    Args:
        text (str): Raw model response that should contain a JSON object.

    Returns:
        dict[str, Any]: Parsed JSON object, or a safe fallback if parsing fails.
    """

    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    return {
        "possible_adverse_event": "Review needed",
        "suspected_drug": "Unable to parse",
        "symptoms": [],
        "severity": "Unknown",
        "seriousness": "Unknown",
        "confidence": 0.0,
        "recommended_action": "Manual pharmacovigilance review recommended.",
        "case_summary": text,
    }


def classify_case(client: OpenAI, patient_text: str) -> dict[str, Any]:
    """Classify one patient message for possible adverse event signals.

    Args:
        client (OpenAI): Configured AI API client.
        patient_text (str): Patient complaint, call note, email, or social post.

    Returns:
        dict[str, Any]: Structured adverse event assessment.
    """

    system_prompt = """
You are an adverse event detection assistant for a pharma pharmacovigilance demo.
Analyze patient text for possible safety signals. Be conservative and escalate unclear but concerning cases.
Return only valid JSON with these keys:
possible_adverse_event, suspected_drug, symptoms, severity, seriousness, confidence, recommended_action, case_summary.

Rules:
- possible_adverse_event must be Yes, No, or Review needed.
- severity must be Low, Medium, High, or Unknown.
- seriousness must be Non-serious, Potentially serious, Serious, or Unknown.
- confidence must be a number from 0 to 1.
- symptoms must be an array of short strings.
- Do not claim this is a final medical or regulatory determination.
""".strip()

    user_prompt = f"Patient text:\n{patient_text}"

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
    )

    raw_answer = response.choices[0].message.content or "{}"
    result = extract_json(raw_answer)
    result["source_text"] = patient_text
    return result


def load_sample_cases() -> pd.DataFrame:
    """Load sample adverse event demo cases.

    Args:
        None.

    Returns:
        pd.DataFrame: Sample cases with an id and patient text column.
    """

    return pd.read_csv(SAMPLE_CASES_PATH)


def normalize_results(results: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert model result dictionaries into a dashboard dataframe.

    Args:
        results (list[dict[str, Any]]): Structured model outputs.

    Returns:
        pd.DataFrame: Flattened table suitable for Streamlit display.
    """

    rows = []
    for index, result in enumerate(results, start=1):
        symptoms = result.get("symptoms", [])
        if not isinstance(symptoms, list):
            symptoms = [str(symptoms)]

        rows.append(
            {
                "case_id": index,
                "possible_adverse_event": result.get("possible_adverse_event", "Unknown"),
                "suspected_drug": result.get("suspected_drug", "Unknown"),
                "symptoms": ", ".join(str(symptom) for symptom in symptoms),
                "severity": result.get("severity", "Unknown"),
                "seriousness": result.get("seriousness", "Unknown"),
                "confidence": result.get("confidence", 0.0),
                "recommended_action": result.get("recommended_action", "Review recommended."),
                "case_summary": result.get("case_summary", ""),
                "source_text": result.get("source_text", ""),
            }
        )

    return pd.DataFrame(rows)


def render_metrics(results_df: pd.DataFrame) -> None:
    """Render high-level pharmacovigilance dashboard metrics.

    Args:
        results_df (pd.DataFrame): Classified adverse event result table.

    Returns:
        None.
    """

    flagged = results_df["possible_adverse_event"].isin(["Yes", "Review needed"]).sum()
    high_severity = (results_df["severity"] == "High").sum()
    serious = results_df["seriousness"].isin(["Potentially serious", "Serious"]).sum()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Cases analyzed", len(results_df))
    col2.metric("Flagged cases", int(flagged))
    col3.metric("High severity", int(high_severity))
    col4.metric("Potentially serious", int(serious))


def analyze_texts(texts: list[str]) -> pd.DataFrame:
    """Analyze multiple patient texts with the configured AI service.

    Args:
        texts (list[str]): Patient messages to classify.

    Returns:
        pd.DataFrame: Classified result table.
    """

    client = get_ai_client()
    results = []

    progress = st.progress(0)
    for index, text in enumerate(texts, start=1):
        results.append(classify_case(client, text))
        progress.progress(index / len(texts))

    return normalize_results(results)


def render_how_to_use() -> None:
    """Render the instructions page for the safety signal monitor.

    Args:
        None.

    Returns:
        None.
    """

    st.title(f"{APP_TITLE} - How to Use")
    st.markdown(
        """
This demo shows how patient complaints, call notes, emails, or social-style messages can be screened for possible safety signals.

How to demo it:
1. Choose Single complaint for a fast one-case demo, or Sample batch for a dashboard view.
2. Paste a copyable case below or use the built-in sample cases.
3. Click analyze.
4. Show flagged cases, severity, seriousness, symptoms, suspected drug, and recommended action.

Best positioning: review acceleration for pharmacovigilance teams, not final regulatory determination.
"""
    )
    st.markdown("### Copyable Demo Cases")
    for case in COPYABLE_CASES:
        st.code(case, language=None)


def render_dashboard() -> None:
    """Render the adverse event detection dashboard page.

    Args:
        None.

    Returns:
        None.
    """

    st.sidebar.title("Demo Modes")
    mode = st.sidebar.radio("Choose input type", ["Single complaint", "Sample batch", "Upload CSV"])
    st.sidebar.markdown(
        """
### CSV format
Upload a CSV with a `text` column.

### Demo line
Detect possible safety signals from patient complaints, call center notes, and emails in seconds.
"""
    )

    results_df: pd.DataFrame | None = None

    if mode == "Single complaint":
        default_text = "After taking CardioX last night, I felt severe dizziness, developed a rash, and had trouble breathing."
        patient_text = st.text_area("Patient complaint or call center note", value=default_text, height=160)

        if st.button("Analyze complaint", type="primary"):
            results_df = analyze_texts([patient_text])

    elif mode == "Sample batch":
        sample_df = load_sample_cases()
        st.dataframe(sample_df, use_container_width=True, hide_index=True)

        if st.button("Analyze sample cases", type="primary"):
            results_df = analyze_texts(sample_df["text"].dropna().astype(str).tolist())

    else:
        uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded_file:
            uploaded_df = pd.read_csv(uploaded_file)
            st.dataframe(uploaded_df, use_container_width=True, hide_index=True)

            if "text" not in uploaded_df.columns:
                st.error("CSV must contain a column named `text`.")
            elif st.button("Analyze uploaded cases", type="primary"):
                results_df = analyze_texts(uploaded_df["text"].dropna().astype(str).tolist())

    if results_df is None:
        st.info("Choose a mode and click analyze to generate the safety dashboard.")
        return

    st.markdown("## Safety Dashboard")
    render_metrics(results_df)

    st.markdown("### Flagged Case Table")
    st.dataframe(
        results_df[
            [
                "case_id",
                "possible_adverse_event",
                "suspected_drug",
                "symptoms",
                "severity",
                "seriousness",
                "confidence",
                "recommended_action",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### Case Summaries")
    for _, row in results_df.iterrows():
        with st.expander(f"Case {row['case_id']}: {row['possible_adverse_event']} - {row['severity']}"):
            st.write(row["case_summary"])
            st.caption(row["source_text"])

    st.warning(
        "Demo only: this is not a final medical, safety, or regulatory determination. "
        "Potential adverse events must be reviewed by qualified pharmacovigilance professionals."
    )


def render_demo_cases_sidebar() -> None:
    """Render copyable demo case texts in the left sidebar.

    Args:
        None.

    Returns:
        None.
    """

    st.sidebar.markdown("### Demo Texts")
    st.sidebar.caption("Copy any text below and paste it into Single complaint.")
    for index, case in enumerate(COPYABLE_CASES, start=1):
        st.sidebar.markdown(
            f'<div class="copy-case-label">📋 Text {index}</div>',
            unsafe_allow_html=True,
        )
        st.sidebar.code(case, language=None)


def main() -> None:
    """Run the adverse event detection dashboard.

    Args:
        None.

    Returns:
        None.
    """

    load_environment()
    st.set_page_config(page_title=APP_TITLE, page_icon=":hospital:", layout="wide")
    render_page_styles()

    st.sidebar.title("Dr. Reddy's Labs")
    st.sidebar.caption("Safety intelligence demo")
    page = st.sidebar.radio("Page", ["Signal monitor", "How to use"])
    render_demo_cases_sidebar()

    st.title(APP_TITLE)
    st.caption("Adverse event signal detection command center")

    if page == "How to use":
        render_how_to_use()
    else:
        render_dashboard()


if __name__ == "__main__":
    main()
