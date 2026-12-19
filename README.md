# Cell Analyzer: Classification of Healthy vs Cancer Cells from Fluorescence Data

Machine Learning | Python | Classification | Data Analysis

## Overview

This repository contains the Python code developed for my thesis on fluorescence measurements of healthy and cancerous cells. The goal is to study whether fluorescence-based numerical features can be used to distinguish healthy cells from cancer cells with supervised machine learning.

The project includes a desktop application with a graphical interface and a command-line script. Both run the same pipeline: data inspection, cleaning, exploratory analysis, statistical testing, and classification with **Logistic Regression** and **Support Vector Machine (SVM)**.

## Project Objectives

- Load and inspect fluorescence measurement data
- Clean and prepare the data (missing values, duplicates, outliers)
- Explore the data visually (EDA)
- Test statistically which features differ between healthy and cancer cells
- Train and tune Logistic Regression and SVM classifiers
- Evaluate and compare the models with standard classification metrics
- Export all tables, plots and trained models

## Repository Contents

| File | Description |
|------|-------------|
| `cell_analyzer_app.py` | Desktop application (tkinter) with tabs for data, exploration, statistics and models |
| `cell_classifier.py` | Command-line version of the same pipeline |
| `requirements.txt` | Python dependencies |

## Technologies and Libraries

- Python 3
- NumPy, Pandas
- SciPy (statistical tests)
- Scikit-learn (models, tuning, metrics)
- Matplotlib, Seaborn (visualization)
- tkinter (graphical interface)
- Joblib (saving trained models)

## Installation

```bash
git clone https://github.com/<your-username>/<your-repository>.git
cd <your-repository>
pip install -r requirements.txt
```

## Usage

### Desktop application

```bash
python cell_analyzer_app.py
```

You can also open the file in Spyder and press Run. In the window:

1. Click **Open data file** and select a CSV or Excel file.
2. Choose the **class column** (healthy / cancer) and the **positive class** (the cancer class, used for precision and recall).
3. Select the **feature columns**.
4. Adjust the settings (test size, cross-validation folds, tuning mode, models, outlier clipping).
5. Click **Run analysis** and browse the results in the tabs.
6. Click **Export results** to save everything to a folder.

If the window closes the Spyder kernel, run the script from a terminal or choose *Execute in an external system terminal* under `Run > Configuration per file`.

### Command line

```bash
python cell_classifier.py --data data.csv --label-col label
```

Useful options: `--features`, `--sheet`, `--test-size`, `--cv`, `--clip-outliers`, `--skip-eda`, `--outdir`.

## Input Data Format

A CSV or Excel table with one row per cell (or sample):

- one column with the class label (for example `healthy` / `cancer`, or `0` / `1`)
- numeric columns with the fluorescence features (for example intensity, area, ratio)

## Project Workflow

1. Dataset loading and inspection
2. Data cleaning: rows without labels, duplicates, outlier detection (1.5 x IQR rule, optional clipping)
3. Exploratory data analysis: class distribution, histograms with KDE, boxplots, violin plots, scatter plots, correlation heatmap
4. Statistical analysis: Shapiro-Wilk normality test, Welch t-test or Mann-Whitney U test per feature, Cohen's d effect size, Benjamini-Hochberg multiple-testing correction
5. Model development and hyperparameter tuning
6. Validation and performance evaluation on a held-out test set
7. Visualization and export of results

## Machine Learning

Two classifiers are trained, each inside a scikit-learn pipeline:

1. Median imputation of missing values
2. Standardization of features
3. Classifier: **Logistic Regression** or **SVM** (linear and RBF kernels)

Hyperparameters (regularization strength `C`, class weights, SVM kernel and gamma) are selected with `GridSearchCV` and stratified k-fold cross-validation on the training set. The imputer and scaler are fitted inside each fold, so no information from the validation or test data leaks into training. The data is split into training and test sets with stratification, and the final metrics are reported on the untouched test set.

## Evaluation Metrics

- Accuracy
- Precision
- Recall (sensitivity)
- F1-score
- Confusion matrix
- ROC curve and ROC-AUC

Precision and recall are computed for the positive class, which should be the cancer class.

## Output

The export function creates a folder containing:

- cleaned data, outlier report and correlation matrix (CSV)
- statistical test results (CSV)
- summary of model metrics (CSV)
- confusion matrices, ROC curves, feature importance, metric comparison, effect sizes, correlation heatmap and class distribution (PNG)
- trained models (`.joblib`)

## Results

<!-- Add your thesis results here: dataset description, number of cells per class, best model, accuracy / AUC, and key figures. -->

## Notes and Limitations

- Results depend on the dataset, the number of cells and how the measurements were taken. Report them together with the experimental conditions.
- Outlier clipping is computed on the whole dataset before splitting, so use it with care. It is off by default.
- Statistical tests treat every row as an independent observation. If several cells come from the same sample or experiment, take that into account when interpreting the p-values.

## Author

<your name> - <university / department> - thesis project

## License

<choose a license, for example MIT>
