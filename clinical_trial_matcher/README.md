# Dr. Reddy's TrialMatch Navigator

A simple clinical trial patient matching demo for Dr. Reddy's Labs.

## What it does

- Collects a patient profile from a simple form.
- Screens the patient against sample clinical trial criteria.
- Produces eligibility status, match score, reasons, exclusion flags, missing information, and next step.
- Ranks trials by match score for a clean CEO demo.

## Run

From the workspace root:

```powershell
.\.venv\Scripts\streamlit.exe run clinical_trial_matcher\app.py
```

## How to Use

1. Open the app.
2. Select the **Matcher** page.
3. Use the default patient profile or copy a patient profile from the **How to use** page.
4. Click **Match patient to trials**.
5. Show ranked matches, eligibility, missing information, and exclusion flags.

## Demo Pitch

**Dr. Reddy's TrialMatch Navigator** helps clinical operations teams pre-screen patients faster, reduce recruitment delays, and explain why a patient may or may not fit a study.

## Important Note

This is a pre-screening demo only. Final eligibility must be verified by qualified study teams using approved protocol criteria, patient consent, and source documents.
