"""Streamlit app for a small AI drug discovery target intelligence copilot."""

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
TARGETS_PATH = APP_DIR / "sample_targets.csv"
MODEL_NAME = "deepseek-chat"
APP_TITLE = "Dr. Reddy's Molecule Discovery Navigator"
COPYABLE_DISCOVERY_PROMPTS = [
    "GLP-1R for obesity and type 2 diabetes with a small molecule differentiation strategy.",
    "NLRP3 for inflammatory cardiometabolic disease with focus on biomarkers and early experiments.",
    "GPR75 for obesity using human genetics as the starting hypothesis.",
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


def load_targets() -> pd.DataFrame:
    """Load the sample drug discovery target database.

    Args:
        None.

    Returns:
        pd.DataFrame: Sample targets with disease, biology, and risk fields.
    """

    return pd.read_csv(TARGETS_PATH)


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
        "target_summary": text,
        "disease_rationale": "Manual review needed.",
        "molecule_strategy": "Manual review needed.",
        "repurposing_candidates": [],
        "key_risks": ["Unable to parse model response"],
        "next_experiments": ["Review target manually"],
        "go_no_go": "Review",
        "confidence": 0.0,
        "ceo_summary": "The target requires manual scientific review before decision-making.",
    }


def build_target_context(target_row: pd.Series, discovery_goal: str, modality: str) -> dict[str, Any]:
    """Build a structured target context for AI analysis.

    Args:
        target_row (pd.Series): Selected target row from the sample database.
        discovery_goal (str): User-selected discovery objective.
        modality (str): Preferred therapeutic modality.

    Returns:
        dict[str, Any]: Target and strategy context for model prompting.
    """

    return {
        "target": target_row["target"],
        "disease_area": target_row["disease_area"],
        "pathway": target_row["pathway"],
        "current_drugs": target_row["current_drugs"],
        "biology_summary": target_row["biology_summary"],
        "known_risks": target_row["known_risks"],
        "sample_biomarkers": target_row["sample_biomarkers"],
        "discovery_goal": discovery_goal,
        "preferred_modality": modality,
    }


def generate_discovery_brief(client: OpenAI, target_context: dict[str, Any]) -> dict[str, Any]:
    """Generate a drug discovery target intelligence brief.

    Args:
        client (OpenAI): Configured AI API client.
        target_context (dict[str, Any]): Selected target data and discovery objective.

    Returns:
        dict[str, Any]: Structured target intelligence and experiment recommendation.
    """

    system_prompt = """
You are a Dr. Reddy's molecule discovery navigator for a pharma demo.
Generate scientifically cautious research hypotheses from the provided sample target context.
Return only valid JSON with these keys:
target_summary, disease_rationale, molecule_strategy, repurposing_candidates, key_risks,
next_experiments, go_no_go, confidence, ceo_summary.

Rules:
- repurposing_candidates, key_risks, and next_experiments must be arrays of short strings.
- go_no_go must be Go, No-go, or Review.
- confidence must be a number from 0 to 1.
- Do not invent proven efficacy, trial success, or regulatory approval.
- Make the output useful for early research prioritization, not patient treatment.
""".strip()

    user_prompt = f"""
Target context:
{json.dumps(target_context, indent=2)}
""".strip()

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )

    raw_answer = response.choices[0].message.content or "{}"
    return extract_json(raw_answer)


def score_target_row(row: pd.Series) -> dict[str, int]:
    """Create simple visual demo scores for the selected target.

    Args:
        row (pd.Series): Selected target row from the target database.

    Returns:
        dict[str, int]: Numeric demo scores for dashboard cards.
    """

    validation_map = {"High": 88, "Medium": 68, "Early": 45}
    competition_map = {"High": 42, "Medium": 63, "Low": 82}
    tractability_map = {"High": 86, "Medium": 66, "Low": 38}

    return {
        "biology_validation": validation_map.get(str(row["validation_level"]), 50),
        "white_space": competition_map.get(str(row["competition_level"]), 55),
        "tractability": tractability_map.get(str(row["tractability"]), 55),
    }


def render_target_dashboard(target_row: pd.Series) -> None:
    """Render target database metrics and context.

    Args:
        target_row (pd.Series): Selected target row from the target database.

    Returns:
        None.
    """

    scores = score_target_row(target_row)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Validation", target_row["validation_level"])
    col2.metric("Competition", target_row["competition_level"])
    col3.metric("Tractability", target_row["tractability"])
    col4.metric("Best demo score", max(scores.values()))

    chart_df = pd.DataFrame(
        [{"score_type": key.replace("_", " ").title(), "score": value} for key, value in scores.items()]
    )
    st.bar_chart(chart_df, x="score_type", y="score", use_container_width=True)

    with st.expander("Target database context"):
        st.write(f"**Pathway:** {target_row['pathway']}")
        st.write(f"**Current drugs / competitors:** {target_row['current_drugs']}")
        st.write(f"**Biology summary:** {target_row['biology_summary']}")
        st.write(f"**Known risks:** {target_row['known_risks']}")
        st.write(f"**Sample biomarkers:** {target_row['sample_biomarkers']}")


def render_discovery_brief(brief: dict[str, Any]) -> None:
    """Render the AI-generated drug discovery brief.

    Args:
        brief (dict[str, Any]): Structured model output for target intelligence.

    Returns:
        None.
    """

    col1, col2 = st.columns(2)
    col1.metric("Go / No-go", brief.get("go_no_go", "Review"))
    col2.metric("Assistant confidence", brief.get("confidence", 0.0))

    st.markdown("### CEO Summary")
    st.success(str(brief.get("ceo_summary", "No summary generated.")))

    st.markdown("### Target Intelligence")
    st.write(f"**Target summary:** {brief.get('target_summary', '')}")
    st.write(f"**Disease rationale:** {brief.get('disease_rationale', '')}")
    st.write(f"**Molecule strategy:** {brief.get('molecule_strategy', '')}")

    col3, col4, col5 = st.columns(3)
    with col3:
        st.markdown("### Repurposing Ideas")
        for item in brief.get("repurposing_candidates", []):
            st.write(f"- {item}")
    with col4:
        st.markdown("### Key Risks")
        for item in brief.get("key_risks", []):
            st.write(f"- {item}")
    with col5:
        st.markdown("### Next Experiments")
        for item in brief.get("next_experiments", []):
            st.write(f"- {item}")


def render_how_to_use() -> None:
    """Render the instructions page for the discovery copilot.

    Args:
        None.

    Returns:
        None.
    """

    st.title(f"{APP_TITLE} - How to Use")
    st.markdown(
        """
This demo shows how an early research team can turn target data into a discovery hypothesis and experiment plan.

How to demo it:
1. Open the Molecule Navigator tab at the top.
2. Pick a target from the sample database.
3. Choose the discovery goal and preferred modality.
4. Click Generate discovery brief.
5. Show the CEO summary, target rationale, molecule strategy, risks, experiments, and go/no-go view.

Best positioning: early research prioritization and faster target discussion.
"""
    )
    st.markdown("### Copyable Discovery Prompts")
    for prompt in COPYABLE_DISCOVERY_PROMPTS:
        st.code(prompt, language=None)


def render_copilot() -> None:
    """Render the drug discovery copilot page.

    Args:
        None.

    Returns:
        None.
    """

    targets_df = load_targets()

    st.markdown("## Discovery Setup")
    col1, col2, col3 = st.columns(3)
    target_name = col1.selectbox("Target", targets_df["target"].tolist())
    discovery_goal = col2.selectbox(
        "Discovery goal",
        ["New molecule hypothesis", "Repurposing screen", "Target prioritization", "Experiment planning"],
    )
    modality = col3.selectbox(
        "Preferred modality",
        ["Small molecule", "Antibody", "Peptide", "RNA therapy", "Modality agnostic"],
    )

    target_row = targets_df.loc[targets_df["target"] == target_name].iloc[0]

    if not st.button("Generate discovery brief", type="primary"):
        st.info("Select a target and click generate to create the target intelligence brief.")
        st.markdown("## Target Dashboard")
        render_target_dashboard(target_row)
        return

    target_context = build_target_context(target_row, discovery_goal, modality)

    with st.spinner("Generating drug discovery hypothesis and experiment plan..."):
        client = get_ai_client()
        brief = generate_discovery_brief(client, target_context)

    st.markdown("## Discovery Brief")
    render_discovery_brief(brief)

    st.markdown("## Target Dashboard")
    render_target_dashboard(target_row)

    st.warning(
        "Demo only: this is early research intelligence, not validated drug discovery output. "
        "Scientific claims require literature review, assay validation, and expert review."
    )


def main() -> None:
    """Run the drug discovery target intelligence copilot.

    Args:
        None.

    Returns:
        None.
    """

    load_environment()
    st.set_page_config(page_title=APP_TITLE, page_icon=":dna:", layout="wide")

    st.title(APP_TITLE)
    st.caption("Drug discovery target intelligence and hypothesis generation")

    navigator_tab, how_to_use_tab = st.tabs(["Molecule Navigator", "How to use"])

    with navigator_tab:
        render_copilot()

    with how_to_use_tab:
        render_how_to_use()


if __name__ == "__main__":
    main()
