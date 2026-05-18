# IPL_Dynamic_Predictor 
  ## A streamlit application used to predict ipl_scores based on ipl_data.csv 
(Dataset from Kaggle: `https://www.kaggle.com/datasets/yuvrajdagur/ipl-dataset-season-2008-to-2017?resource=download`)

## Architecture
``` text
IPL_Dynamic_Predictor
|
|__ipl_data.csv
|__main.py
|__models.py

```
## Tech Stack
- Streamlit
- Pickle
- Python
- Scikit-Learn
- XGBoost

## Working:
### 1. Run the models.py 
  `python run models.py` --# This creates .pkl models (lr,rf,xgb)
### 2. Run the streamlit app main.py
  `python -m streamlit run main.py` --# This opens a streamlit application on `localhost:8501`

## Models:
 - Linear Regression
 - RandomForest Classifier
 - XGBoost

## Key Features:
- Dynamic UX Jersey Theme Engine: Features an embedded CSS injection engine that detects the user's selected batting team from the dropdown and instantly morphs the interface canvas (background linear gradients, titles, metric values, and button accents) to accurately mirror the team's official franchise colors in real-time.

- Live In-Game Momentum Simulation: Rather than predicting a simple pre-match outcome, users can use sliders to input real-time match variables (overs, runs, wickets, and runs/wickets lost in the last 5 overs) to watch how the algorithms actively recalculate targets mid-innings.

- Visual Projection Matrix: Evaluates the selected models side-by-side, outputting dynamic numeric metrics alongside a comparative horizontal bar chart showing variance in prediction curves.

GitHub repository: `https://github.com/donthi-nishitha-4/IPL_Dynamic_Predictor`
```markdown

[![Dataset Source](https://img.shields.shields.io/badge/Dataset-Kaggle-blue?style=flat&logo=kaggle)](https://www.kaggle.com/datasets/yuvrajdagur/ipl-dataset-season-2008-to-2017)
