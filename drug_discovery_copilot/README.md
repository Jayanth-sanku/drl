# Dr. Reddy's Molecule Discovery Navigator

A small molecule discovery and target intelligence navigator for Dr. Reddy's Labs.

## What it does

- Lets the user select a disease target and discovery goal.
- Shows simple target dashboard metrics for validation, competition, and tractability.
- Generates a target intelligence brief with:
  - Target summary
  - Disease rationale
  - Molecule strategy
  - Repurposing ideas
  - Key scientific risks
  - Suggested next experiments
  - Go / no-go style recommendation

## Run

From the workspace root:

```powershell
.\.venv\Scripts\streamlit.exe run drug_discovery_copilot\app.py
```

## How to Use

1. Open the app.
2. Click the **Molecule Navigator** tab at the top.
3. Choose a target, discovery goal, and preferred modality.
4. Click **Generate discovery brief**.
5. Show the CEO summary, molecule strategy, risks, experiments, and go/no-go recommendation.

The **How to use** tab is also available at the top of the app with copyable discovery prompts.

## Demo Pitch

**Dr. Reddy's Molecule Discovery Navigator** helps early research teams quickly turn target data into a boardroom-ready molecule strategy, discovery hypothesis, and experiment plan.

## Important Note

This is not molecular docking, QSAR, or validated wet-lab discovery. It is an early research intelligence prototype for target prioritization and hypothesis generation.
