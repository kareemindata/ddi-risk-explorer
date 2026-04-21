# Product Specification DDI Risk Explorer

## Target Users
- Researchers in ML  bioinformatics
- Engineers evaluating ML systems
- Portfolio reviewers (PhD  hiring committees)

## Core Problem
Users cannot easily test or understand drug-drug interaction predictions from research models.

## Solution
Provide an interactive system that
- accepts two drugs as input
- predicts interaction risk
- returns interpretable outputs

## MVP Features
- Input drug A + drug B
- Output
  - interaction probability
  - predicted class  label
  - confidence score
- API endpoint for inference
- Simple demo UI
- Disclaimer and limitations

## Inputs
- Drug identifiers (names or IDs)

## Outputs
- Risk score (0–1)
- Top predicted interaction type(s)
- Confidence

## Out of Scope (V1)
- Multi-drug interactions
- Full clinical recommendations
- EHR integration
- Real-time hospital deployment

## Success Criteria
- End-to-end inference works
- API responds correctly
- Demo usable by non-expert
- Model behavior reproducible
- Clear explanation of limitations

## Demo UX
- Simple input fields
- Predict button
- Result card with
  - score
  - label
  - explanation note
