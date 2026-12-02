# Integrations

Bridges the sibling folders next to this repo:

- `../Computer Vision code/Hand_Gesture_Project` — gesture vocabulary
- `../robotic_nlp_manipulation` — classic RoboLang NLP pipeline

## Gesture → robot command

```powershell
python scripts/run_gesture_robolang.py --list
python scripts/run_gesture_robolang.py --gesture pinch --robot ur5
```

## Side-by-side with legacy NLP stack

```powershell
python scripts/compare_sibling_pipeline.py --command "Pick up the red cube."
```
