"""Streamlit app for matching patients to clinical trials with AI."""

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
TRIALS_PATH = APP_DIR / "sample_trials.csv"
MODEL_NAME = "deepseek-chat"
APP_TITLE = "Dr. Reddy's TrialMatch Navigator"
COPYABLE_PATIENT_PROFILES = [
    "58-year-old in Mumbai with type 2 diabetes, HbA1c 8.1%, eGFR 72, taking metformin and atorvastatin.",
    "46-year-old in Delhi with diabetic kidney disease, eGFR 52, albuminuria documented, stable ARB therapy.",
    "62-year-old in Hyderabad with high LDL despite statin therapy, no active liver disease, no severe muscle symptoms.",
]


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


def load_trials() -> pd.DataFrame:
    """Load the sample clinical trial database.

    Args:
        None.

    Returns:
        pd.DataFrame: Trial records with inclusion and exclusion criteria.
    """

    return pd.read_csv(TRIALS_PATH)


def build_patient_profile(
    age: int,
    condition: str,
    location: str,
    medications: str,
    lab_notes: str,
    medical_history: str,
) -> dict[str, Any]:
    """Build a structured patient profile from form fields.

    Args:
        age (int): Patient age in years.
        condition (str): Primary disease or indication.
        location (str): Patient city, region, or country.
        medications (str): Current or recent medications.
        lab_notes (str): Relevant labs, biomarkers, or organ function notes.
        medical_history (str): Relevant diagnoses, comorbidities, or exclusions.

    Returns:
        dict[str, Any]: Structured patient profile for trial matching.
    """

    return {
        "age": age,
        "condition": condition,
        "location": location,
        "medications": medications,
        "lab_notes": lab_notes,
        "medical_history": medical_history,
    }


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
        "eligibility": "Review needed",
        "match_score": 0,
        "reasons": [text],
        "exclusion_flags": ["Unable to parse model response"],
        "missing_information": ["Manual review needed"],
        "recommended_next_step": "Review trial criteria manually.",
    }


def match_trial(client: OpenAI, patient_profile: dict[str, Any], trial: dict[str, Any]) -> dict[str, Any]:
    """Evaluate one patient against one clinical trial.

    Args:
        client (OpenAI): Configured AI API client.
        patient_profile (dict[str, Any]): Patient profile fields.
        trial (dict[str, Any]): Clinical trial record and eligibility criteria.

    Returns:
        dict[str, Any]: Structured eligibility assessment for the trial.
    """

    system_prompt = """
You are a Dr. Reddy's clinical trial pre-screening assistant for a pharma demo.
Compare the patient profile against the trial criteria.
Return only valid JSON with these keys:
eligibility, match_score, reasons, exclusion_flags, missing_information, recommended_next_step.

Rules:
- eligibility must be Eligible, Not eligible, or Review needed.
- match_score must be an integer from 0 to 100.
- reasons, exclusion_flags, and missing_information must be arrays of short strings.
- Be conservative. If criteria are unclear or data is missing, use Review needed.
- Do not claim final eligibility. This is pre-screening only.
""".strip()

    user_prompt = f"""
Patient profile:
{json.dumps(patient_profile, indent=2)}

Trial:
{json.dumps(trial, indent=2)}
""".strip()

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
    result["trial_id"] = trial.get("trial_id", "Unknown")
    result["trial_name"] = trial.get("trial_name", "Unknown")
    result["phase"] = trial.get("phase", "Unknown")
    result["location"] = trial.get("location", "Unknown")
    return result


def normalize_match_results(results: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert match results into a dashboard dataframe.

    Args:
        results (list[dict[str, Any]]): Structured model outputs.

    Returns:
        pd.DataFrame: Flattened trial match result table.
    """

    rows = []
    for result in results:
        rows.append(
            {
                "trial_id": result.get("trial_id", "Unknown"),
                "trial_name": result.get("trial_name", "Unknown"),
                "phase": result.get("phase", "Unknown"),
                "location": result.get("location", "Unknown"),
                "eligibility": result.get("eligibility", "Review needed"),
                "match_score": int(result.get("match_score", 0) or 0),
                "reasons": "; ".join(result.get("reasons", [])),
                "exclusion_flags": "; ".join(result.get("exclusion_flags", [])),
                "missing_information": "; ".join(result.get("missing_information", [])),
                "recommended_next_step": result.get("recommended_next_step", "Review manually."),
            }
        )

    return pd.DataFrame(rows).sort_values(by="match_score", ascending=False)


def analyze_trials(patient_profile: dict[str, Any], trials_df: pd.DataFrame) -> pd.DataFrame:
    """Analyze one patient against all sample clinical trials.

    Args:
        patient_profile (dict[str, Any]): Structured patient profile fields.
        trials_df (pd.DataFrame): Sample clinical trial table.

    Returns:
        pd.DataFrame: Ranked trial match results.
    """

    client = get_ai_client()
    results = []
    progress = st.progress(0)

    trial_records = trials_df.to_dict(orient="records")
    for index, trial in enumerate(trial_records, start=1):
        results.append(match_trial(client, patient_profile, trial))
        progress.progress(index / len(trial_records))

    return normalize_match_results(results)


def render_patient_form() -> dict[str, Any]:
    """Render patient profile inputs.

    Args:
        None.

    Returns:
        dict[str, Any]: Patient profile collected from Streamlit inputs.
    """

    st.markdown("## Patient Profile")
    col1, col2, col3 = st.columns(3)

    age = col1.number_input("Age", min_value=1, max_value=100, value=58)
    condition = col2.text_input("Primary condition", value="Type 2 diabetes with cardiovascular risk")
    location = col3.text_input("Location", value="Mumbai, India")

    medications = st.text_area(
        "Current medications",
        value="Metformin, atorvastatin, low-dose aspirin",
        height=80,
    )
    lab_notes = st.text_area(
        "Labs / biomarkers / organ function",
        value="HbA1c 8.1%, eGFR 72, no severe liver impairment",
        height=80,
    )
    medical_history = st.text_area(
        "Medical history and notes",
        value="No active cancer, no recent major bleeding, no pregnancy, willing to travel for visits",
        height=100,
    )

    return build_patient_profile(age, condition, location, medications, lab_notes, medical_history)


def render_metrics(results_df: pd.DataFrame) -> None:
    """Render trial matching dashboard metrics.

    Args:
        results_df (pd.DataFrame): Ranked trial match result table.

    Returns:
        None.
    """

    eligible_count = (results_df["eligibility"] == "Eligible").sum()
    review_count = (results_df["eligibility"] == "Review needed").sum()
    top_score = int(results_df["match_score"].max()) if not results_df.empty else 0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Trials screened", len(results_df))
    col2.metric("Eligible", int(eligible_count))
    col3.metric("Review needed", int(review_count))
    col4.metric("Top match score", top_score)


def render_how_to_use() -> None:
    """Render the instructions page for the clinical trial matcher.

    Args:
        None.

    Returns:
        None.
    """

    st.title(f"{APP_TITLE} - How to Use")
    st.markdown(
        """
This demo shows how clinical operations teams can pre-screen a patient against multiple trial criteria.

How to demo it:
1. Open the Matcher page.
2. Use the default patient profile or copy one of the profiles below into the form fields.
3. Click Match patient to trials.
4. Show ranked trial matches, match scores, missing information, and exclusion flags.

Best positioning: faster trial recruitment support and clearer pre-screening decisions.
"""
    )
    st.markdown("### Copyable Patient Profiles")
    for profile in COPYABLE_PATIENT_PROFILES:
        st.code(profile, language=None)


def render_matcher() -> None:
    """Render the clinical trial matcher page.

    Args:
        None.

    Returns:
        None.
    """

    trials_df = load_trials()
    st.sidebar.title("Trial Database")
    st.sidebar.write(f"{len(trials_df)} sample trials loaded")
    st.sidebar.markdown(
        """
### Demo line
Pre-screen patients against trial criteria in seconds and show why they match or fail.
"""
    )

    patient_profile = render_patient_form()

    with st.expander("View sample trial database"):
        st.dataframe(trials_df, use_container_width=True, hide_index=True)

    if not st.button("Match patient to trials", type="primary"):
        st.info("Fill the patient profile and click match to generate ranked trial recommendations.")
        return

    with st.spinner("Screening patient against trial criteria..."):
        results_df = analyze_trials(patient_profile, trials_df)

    st.markdown("## Trial Matching Dashboard")
    render_metrics(results_df)

    st.markdown("### Ranked Trial Matches")
    st.dataframe(
        results_df[
            [
                "trial_id",
                "trial_name",
                "phase",
                "location",
                "eligibility",
                "match_score",
                "recommended_next_step",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### Match Reasoning")
    for _, row in results_df.iterrows():
        with st.expander(f"{row['trial_id']} - {row['trial_name']} ({row['eligibility']}, {row['match_score']})"):
            st.markdown(f"**Reasons:** {row['reasons'] or 'None listed'}")
            st.markdown(f"**Exclusion flags:** {row['exclusion_flags'] or 'None listed'}")
            st.markdown(f"**Missing information:** {row['missing_information'] or 'None listed'}")
            st.markdown(f"**Next step:** {row['recommended_next_step']}")

    st.warning(
        "Demo only: this is pre-screening support, not final clinical trial eligibility. "
        "Qualified study teams must verify criteria, consent, and source documents."
    )


def main() -> None:
    """Run the clinical trial matcher dashboard.

    Args:
        None.

    Returns:
        None.
    """

    load_environment()
    st.set_page_config(page_title=APP_TITLE, page_icon=":mag:", layout="wide")

    st.sidebar.title("Dr. Reddy's Labs")
    st.sidebar.caption("Clinical operations demo")
    page = st.sidebar.radio("Page", ["Matcher", "How to use"])

    st.title(APP_TITLE)
    st.caption("Clinical trial patient matching and pre-screening")

    if page == "How to use":
        render_how_to_use()
    else:
        render_matcher()


if __name__ == "__main__":
    main()
