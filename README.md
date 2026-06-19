# Dr. Reddy's Labs AI Demo Workspace

This workspace contains four simple pharma AI demos prepared for Dr. Reddy's Labs.

## Setup

Keep the configured API key in the root `.env` file.

Install dependencies in the shared virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run Dr. Reddy's MedInfo Assistant

```powershell
.\.venv\Scripts\streamlit.exe run drug_info_ai\app.py
```

## Run Dr. Reddy's Safety Signal Monitor

```powershell
.\.venv\Scripts\streamlit.exe run adverse_event_ai\app.py
```

## Run Dr. Reddy's TrialMatch Navigator

```powershell
.\.venv\Scripts\streamlit.exe run clinical_trial_matcher\app.py
```

## Run Dr. Reddy's Molecule Discovery Navigator

```powershell
.\.venv\Scripts\streamlit.exe run drug_discovery_copilot\app.py
```

## Projects

- `drug_info_ai/`: Medical information assistant with lightweight local retrieval.
- `adverse_event_ai/`: Safety signal monitoring dashboard for pharmacovigilance review.
- `clinical_trial_matcher/`: Clinical trial patient matching and pre-screening dashboard.
- `drug_discovery_copilot/`: Molecule discovery, target intelligence, and hypothesis navigator.

Each app has an in-app **How to use** page with copyable demo questions or prompts.
