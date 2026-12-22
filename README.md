# Student Performance Prediction System

A web app that predicts a student's final grade (0 to 20) from the first period grade and study habits. It helps teachers spot students who may need support while there is still time to act.

## Run it

You need Python 3.11 or newer.

```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app opens at http://localhost:8501. The model trains in a few seconds the first time the page loads.

## Files

| File | What it is |
|---|---|
| `app.py` | All the code: data loading, model training and the web app |
| `student_performance.csv` | Dataset of 649 students |
| `requirements.txt` | Python libraries needed |
| `Project_Report.pdf` | Project report with screenshots |

## Results

Three models were compared with 5-fold cross-validation, and Random Forest scored best. On 130 students it had never seen, its average error was 1.2 marks out of 20 (R² = 0.66).

The second period grade is not used, even though it would raise R² to 0.86. It arrives late in the year, when there is less time to help.

## Dataset

P. Cortez (2008). Student Performance [Dataset], Portuguese course file. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T. Licence: CC BY 4.0. The separator was changed from semicolons to commas; the data is unchanged.

Built with help from Claude Code, an AI coding assistant.
