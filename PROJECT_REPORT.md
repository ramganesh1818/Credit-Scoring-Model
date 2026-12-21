# Credit Scoring Model — Project Report

## Abstract

This educational project demonstrates a binary classification workflow for predicting a **simulated delinquency event in the next 12 months** using historical financial variables. Logistic Regression, a Decision Tree, and a Random Forest are trained and compared using stratified cross-validation and a held-out test dataset. In the generated experiment, Logistic Regression has the highest mean validation ROC-AUC (0.7643) and achieves a test ROC-AUC of 0.8018. At an illustrative probability threshold of 0.50, it achieves 82.63% accuracy but only 23.45% recall. A separate training-only threshold study demonstrates the precision–recall tradeoff. All financial records and outcomes are fictional. No real credit assessment is performed.

## 1. Objective

- Transform financial history into measurable predictive features.
- Train three binary classifiers and compare their effectiveness.
- Evaluate using accuracy, precision, recall, F1-score, ROC-AUC, and a confusion matrix.
- Provide a reproducible dataset, training code, saved pipeline, and local prediction demonstration.

## 2. Dataset

The synthetic CSV contains 8,000 independent fictional records, with 9 historical input attributes and a binary future outcome; the identifier is excluded from the model. There are 1,534 positive outcomes (19.175%). The 6,400-record training partition and 1,600-record test partition are stratified by outcome. The test partition contains 307 positive and 1,293 negative outcomes.

The simulated outcome is probabilistic, generated using a hypothetical formula involving debt-to-income, utilization, late and missed payment counts, savings, credit history, and account count plus random noise. Therefore, the reported performance shows how well models recover patterns in this generator, not how well they predict real-world credit outcomes.

Missing inputs: monthly income (207), credit balance (183), savings (170), and late-payment count (188). The missing data are deliberately introduced by the generator to demonstrate preprocessing.

## 3. Feature engineering

| Engineered feature | Definition |
| --- | --- |
| Debt-to-income | Monthly debt repayment / monthly income |
| Credit utilization | Credit balance / credit limit |
| Savings-to-income | Liquid savings / monthly income |
| Payment issue rate | (Late-payment months + missed-payment months) / 12 |
| Credit history years | Credit history months / 12 |

The 9 raw and 5 engineered features are used together. Ratios with missing or zero denominators become missing values; imputation is fit within each training fold rather than on the entire dataset. Logistic Regression additionally scales the features within the training pipeline.

## 4. Methodology

```text
Fictional dataset -> Stratified 80/20 split
                           |
                       Training (80%)
                           |
        Five-fold stratified cross-validation
                           |
  Feature engineering -> median imputation -> model fit
                           |
             Select highest mean CV ROC-AUC
                           |
                Refit on training records
                           |
                 Evaluate held-out test (20%)
                           |
          Save pipeline and evaluation -> Local demo
```

Logistic Regression uses a regularized linear classifier; the Decision Tree uses a bounded depth of 5 and a minimum of 45 samples in a leaf; Random Forest uses 180 trees, maximum depth 8 and at least 15 samples in a leaf. These settings are fixed for this educational comparison; exhaustive hyperparameter tuning is not performed. The alternative threshold study uses out-of-fold training predictions.

## 5. Measured results

**Positive class:** simulated delinquency; all threshold-dependent metrics below use 0.50.

| Model | Training CV ROC-AUC | Test accuracy | Test precision | Test recall | Test F1-score | Test ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.7643 | 0.8263 | 0.6261 | 0.2345 | 0.3412 | 0.8018 |
| Decision Tree | 0.7319 | 0.8269 | 0.6415 | 0.2215 | 0.3293 | 0.7380 |
| Random Forest | 0.7557 | 0.8269 | 0.6667 | 0.1954 | 0.3023 | 0.7904 |

The selected model is Logistic Regression because it has the highest mean **training CV ROC-AUC**, not because it has the highest test accuracy. The standard deviation of its five cross-validation ROC-AUC scores is 0.0127. The test average precision is 0.5331.

An always-negative prediction would achieve 80.81% accuracy on this test set because the classes are imbalanced. Accuracy alone is therefore misleading.

### Confusion matrix: Logistic Regression at 0.50

| | Predicted no delinquency | Predicted delinquency |
| --- | ---: | ---: |
| Actual no delinquency | 1,250 (TN) | 43 (FP) |
| Actual delinquency | 235 (FN) | 72 (TP) |

- Accuracy = (TP + TN) / all records.
- Precision = TP / (TP + FP): the fraction of predicted positives that are positive.
- Recall = TP / (TP + FN): the fraction of positive records detected.
- F1 = harmonic mean of precision and recall.
- ROC-AUC = how well predicted scores rank positive versus negative records across possible thresholds; it does not establish calibration or performance at a particular threshold.

### Threshold exploration

A grid of thresholds from 0.10 to 0.80 in increments of 0.01 was assessed using Logistic Regression's out-of-fold predictions on **training data only**. Maximizing F1 selected 0.23 (training OOF F1 = 0.4851). Applying that threshold to the held-out test produced:

| Threshold | Accuracy | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: | ---: |
| 0.50 | 82.63% | 62.61% | 23.45% | 34.12% |
| 0.23 (training-selected) | 76.13% | 42.33% | 67.43% | 52.01% |

Reducing the threshold in this synthetic experiment detects more of the simulated positive outcomes at the cost of more false positives and lower accuracy. ROC-AUC is unchanged when the same model probabilities are used. The local demo retains 0.50 as its illustrative default. Neither threshold is suitable for real lending decisions without separate validation.

Charts supplied in `outputs/`: class balance and debt-to-income distribution, model comparison, ROC curves, and confusion matrix. The individual held-out predictions are saved as CSV for reproducibility.

## 6. Implementation and validation

The project is implemented in Python using pandas for tabular data, NumPy for synthetic data, scikit-learn for pipelines and model training, Matplotlib for charts, and joblib for model persistence. The local web app loads the actual selected trained pipeline, validates input, and renders evaluation results. Python's built-in HTTP server exposes the local prediction API. The application shows engineered ratios and a warning for values outside broad synthetic training ranges.

The included seven automated tests check reproducible synthetic data, correct feature calculations, handling of zero denominators, valid predictions, rejection of invalid inputs, out-of-range warnings, and independent recomputation of ROC-AUC and confusion matrix from the held-out predictions.

## 7. Limitations and future work

- All data and labels are simulated; results lack external validity and have no real lending meaning.
- The generator itself produces the target from hypothesized features, which can favor certain model structures.
- The default threshold has low recall. The alternate threshold analysis shows a tradeoff rather than solving every error.
- The reported test AUC is a point estimate; uncertainty intervals and robust external validation are not provided.
- No demographic information is available, which prevents real-world fairness evaluation; omitting demographics does not guarantee fairness.
- For legitimate research with real authorized data, establish time-based and borrower-grouped splits, investigate data quality and leakage, measure calibration and subgroup performance, evaluate stability over time, and document limits and governance before operational consideration.

## 8. Conclusion

The implemented project meets the educational objective: the dataset, engineered features, three classification pipelines, evaluation metrics, threshold analysis, saved model, and interactive demo all work together. Logistic Regression provides the strongest ranking performance in this synthetic comparison. The observed threshold tradeoff demonstrates why classification performance must be evaluated with multiple metrics, rather than declaring a model successful solely because its accuracy is high.
