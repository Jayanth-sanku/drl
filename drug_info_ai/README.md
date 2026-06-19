# Dr. Reddy's MedInfo Assistant

A simple medical information assistant demo for Dr. Reddy's Labs.

## What it does

- Answers drug information questions in a structured medical-information format.
- Uses the configured API key from the workspace `.env`.
- Retrieves small local demo notes from `drug_info_ai/data/drug_notes/` before answering.
- Shows the matched local context in the UI for a lightweight RAG-style demo.

## Run

From the workspace root:

```powershell
.\.venv\Scripts\streamlit.exe run drug_info_ai\app.py
```

## How to Use

1. Open the app.
2. Select the **Assistant** page.
3. Copy one of the demo questions into the chat box.
4. Show the structured answer and expand the retrieved context.

## Demo Questions

- Can metformin be taken with ibuprofen?
- What should a patient know about warfarin?
- What are common side effects of atorvastatin?
- Who should avoid amoxicillin?

## Demo Positioning

Position this as a fast prototype for medical information, pharmacy support, and internal pharma teams. It is not a clinical decision system; the app deliberately includes safety language and asks users to verify decisions with qualified clinicians and approved product information.
