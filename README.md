# Hospital readmission within 30 days

[Open the dashboard](https://hospital-readmission-ra8ibuwbegtmxypv76leik.streamlit.app/) · [Aggregate evaluation](summary.json) · [Source dataset](https://doi.org/10.24432/C5230J)

**How useful is a readmission flag?** The model flagged 936 of 2,216 recorded early returns in the test data. It missed 1,280 and produced 4,335 false alerts. At the validation-selected 13% cutoff, precision was 17.8% and recall was 42.2%. This retrospective study is unsuitable for patient decisions.

## Design

The source is the UCI Diabetes 130-US Hospitals dataset for 1999–2008. It contains 101,766 encounters. Excluding death and hospice codes 11, 13, 14, 19, 20 and 21 leaves 99,343 encounters from 69,990 patients. The positive outcome is the source label `<30`. Later returns and no recorded readmission are negative. Care received elsewhere may be missed.

Patients were randomly separated 60/20/20 into training, validation and test groups. Repeat encounters stay with the patient and contribute separately to the metrics. This measures neither temporal nor external generalisation. Eight numeric utilisation and encounter features are available at discharge. No patient identifier, age, sex, race or outcome label is a predictor.

| Model | Validation average precision | Validation ROC AUC |
|---|---:|---:|
| Standardised logistic regression | 0.19753 | 0.63425 |
| Histogram gradient boosting | 0.19795 | 0.63772 |

The difference is small. Boosting was selected by average precision. The validation F1 grid ran from 1% to 50% in one-point increments. The app slider changes validation results only. No clinical cost or intervention benefit was estimated.

The 19,802 test encounters had average precision 0.199 versus 0.112 for a constant training-rate score. ROC AUC was 0.630 and Brier score was 0.0963. Rate plots use ten groups sorted by predicted score. Age comparisons are descriptive, with no uncertainty intervals or full fairness assessment.

## Reproduction

The app reads only summary.json. Install requirements.txt and run `python -m streamlit run app.py`. For offline reproduction use Python 3.12, install requirements-analysis.txt and download the [original ZIP](https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip) outside the repository. Run `python evaluate.py /path/to/archive.zip` then `python -m unittest`. The script checks the ZIP hash before processing. Do not commit raw records.

The [original simulation](https://github.com/Mwauramos/hospital-readmission/tree/429f069782df9dc74d695edb7bda81ce762d2a71) is retained for reference. The legacy data, outputs, src and contribution files belong to that simulation. No synthetic model or SHAP chart is used in the new evaluation.

Clore, Cios, DeShazo and Strack (2014). [Diabetes 130-US Hospitals for Years 1999–2008](https://doi.org/10.24432/C5230J), UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Adapted into grouped model evaluations.
