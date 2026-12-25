# Healthcare Predictive Analytics: Diabetes Screening Prediction

## Project overview
This learning project uses the synthetic `diabetes_screening.csv` dataset supplied in the VirtualWorks Task 5 project files. It trains a Logistic Regression classifier to predict the dataset's binary `diabetes` label from screening variables.

**Important:** This is an educational exercise using synthetic data. It is not a medical device, diagnostic system, clinical decision-support tool, or substitute for professional medical assessment. Do not use it to make decisions about real patients.

## Dataset
- Records: 1000
- Input features: 8
- Target: `diabetes` (0 = negative label, 1 = positive label)
- Class counts: 0 = 639; 1 = 361
- Source: VirtualWorks-provided synthetic practice data in the Task 5 ZIP. The source README states that no row represents a real patient, hospital, or pharmacy.

## Data cleaning
The following zero values were treated as missing because zero is not a plausible measured value for these screening measurements:
- `glucose_mg_dl`: 7 zero value(s)
- `blood_pressure_mm_hg`: 45 zero value(s)
- `skin_thickness_mm`: 264 zero value(s)
- `insulin_mu_ml`: 468 zero value(s)
- `bmi`: 8 zero value(s)
- Total invalid zero cells converted to missing: 792
- Rows containing at least one such value: 628
- Exact duplicate rows: 0
- No rows were removed.
- Zero in `pregnancies` was retained because it is a valid value.
- Missing values were imputed using the median. Crucially, the imputer is inside the model pipeline, so medians are learned from the training set only and then applied to the test set. This avoids test-set leakage.
- `family_history_score` was not altered because the supplied files do not define a valid range for it.

The cleaned CSV stores these invalid zeros as blank/missing values. Imputation occurs during model training.

## Method
1. Separate predictors from the `diabetes` target.
2. Split into 80% training and 20% test data using `random_state=42` and stratification.
3. Use median imputation, standard scaling, and Logistic Regression.
4. Compare with a majority-class baseline that always predicts class 0.
5. Evaluate on the held-out test set using accuracy, recall, precision, F1-score, and a confusion matrix.

## Results
| Metric | Majority-class baseline | Logistic Regression |
|---|---:|---:|
| Accuracy | 0.640 | 0.830 |
| Recall (class 1) | 0.000 | 0.708 |
| Precision (class 1) | 0.000 | 0.797 |
| F1-score (class 1) | 0.000 | 0.750 |

Logistic Regression confusion matrix (rows = actual class, columns = predicted class):
```text
[[115  13]
 [ 21  51]]
```
Baseline confusion matrix:
```text
[[128   0]
 [ 72   0]]
```

On this fixed split, Logistic Regression achieved 83.0% accuracy and 70.8% recall for the positive class. The majority baseline achieved 64.0% accuracy but zero recall for class 1 because it never predicts a positive case. The model therefore provides a more informative result than accuracy alone.

## Limitations and fairness
- The dataset is synthetic and may not represent real-world populations, clinical measurements, or disease prevalence.
- The model can make false-positive and false-negative predictions. In this test set, it produced 13 false positives and 21 false negatives.
- Performance may differ across age groups or other population groups. Group-level fairness was not established by this exercise.
- The dataset's labels and feature-generation process are not clinically validated. Results must not be interpreted as medical diagnosis or risk assessment.
- A single random split is only a basic evaluation. A real research study would need external validation, careful subgroup analysis, calibration, and clinical governance.

## Reproducibility
Open `diabetes_prediction.ipynb` in Jupyter or Google Colab and run all cells from top to bottom. The notebook includes the cleaning, split, training, baseline comparison, metrics, and interpretation.

## Files
- `diabetes_prediction.ipynb`: complete executable analysis
- `diabetes_screening_cleaned.csv`: cleaned copy with invalid zero values marked missing
- `README.md`: project documentation and results
- `model_report.docx`: formatted report
