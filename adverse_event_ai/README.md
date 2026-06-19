# Dr. Reddy's Safety Signal Monitor

A simple safety signal monitoring dashboard for a Dr. Reddy's Labs demo.

## What it does

- Analyzes patient complaints, call center notes, emails, or social-style posts.
- Detects possible adverse event signals from unstructured text.
- Extracts suspected drug, symptoms, severity, seriousness, confidence, action, and case summary.
- Supports one complaint, built-in sample batch, or uploaded CSV.

## Run

From the workspace root:

```powershell
.\.venv\Scripts\streamlit.exe run adverse_event_ai\app.py
```

## How to Use

1. Open the app.
2. Select **Signal monitor**.
3. Use **Single complaint** for one case or **Sample batch** for dashboard metrics.
4. Click analyze and show severity, seriousness, symptoms, suspected drug, and recommended action.

## CSV Upload Format

Upload a CSV with a `text` column:

```csv
text
"After taking Drug X, I felt severe dizziness and developed a rash."
```

## Demo Pitch

**Dr. Reddy's Safety Signal Monitor** helps pharmacovigilance teams detect possible safety signals from unstructured patient communication in seconds. It is a review accelerator, not a replacement for qualified medical or regulatory judgment.
