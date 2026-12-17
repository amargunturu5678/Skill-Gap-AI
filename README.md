# Skill Gap AI

Skill Gap AI predicts an employee's main skill gap from their skill ratings and performance metrics, then recommends a matching training programme. A scikit-learn Random Forest model is served through a Flask web app. The repository also contains a full comparison of machine learning algorithms, many of them implemented from scratch.

Built as a team project (4 members) for the 21CSC305P Machine Learning course at SRM Institute of Science and Technology, 2026.

## What it does

- **Input:** eight skill ratings (Python, SQL, Communication, Problem Solving, Machine Learning, Git, Cloud, JavaScript; each from 1 to 10) and five performance metrics (tasks completed, tasks delayed, projects completed, attendance %, performance score).
- **Output:** the predicted skill gap, a recommended training course, its priority, a bar chart of the employee's skills with the weakest one highlighted, and the model's probability for each of the 8 classes.

## Tech stack

Python · scikit-learn · pandas · NumPy · Flask · Jinja2 · HTML/CSS · joblib

## Model and results

Dataset: 2,000 employees across 15 job roles, 13 numeric features and 8 skill-gap classes (`skill_gap_ai_dataset_2000_15_roles.csv`). The data is synthetic.

The training pipeline (`train_skill_gap_model.py`):

1. Validates the schema, checking for missing values, duplicate rows and non-numeric features.
2. Leaves out leakage columns (`Training_Priority`, `Recommended_Training`), the ID column and `Role`.
3. Makes a stratified 80/20 train/test split (1,600 / 400 rows).
4. Tunes a Random Forest with `RandomizedSearchCV`: 20 candidates, 5-fold stratified CV, scored by macro F1, with balanced class weights for the rare classes.
5. Compares it with a majority-class baseline and a decision tree on the untouched test set.

| Model (400-row test set) | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| Majority-class baseline | 22.8% | 0.046 | 0.084 |
| Decision tree | 41.8% | 0.336 | 0.428 |
| **Tuned Random Forest (deployed, 250 trees)** | **51.3%** | **0.431** | **0.515** |

The tuned forest is more than twice as accurate as the baseline. Running the training script writes the metrics, confusion matrix and feature importances to `artifacts/`.

### Wider algorithm comparison

`notebooks/SkillGap_AI_Units1to5_Analysis.ipynb` compares 22 classifiers with 5-fold cross-validation. Several algorithms are written from scratch: K-Means, a Gaussian mixture trained with EM, PCA, Bayesian logistic regression with the Laplace approximation, hidden Markov model routines (forward-backward, Viterbi and Baum-Welch), a Kalman filter with RTS smoother, AdaBoost (SAMME) and bagging. Each from-scratch version is checked against the library result. Key findings:

- A **linear SVM** gave the best cross-validated weighted F1 (0.553, accuracy 57.2%).
- Adding the employee's **job role** as a feature raised logistic-regression accuracy to **89.4%**, a far bigger gain than switching to any ensemble method.

## Project structure

```text
app.py                          Flask web interface
predict_skill_gap.py            Input validation, model loading, prediction, recommendations (also a CLI)
train_skill_gap_model.py        Training and evaluation pipeline
step8/9/10_*.py                 Shortcuts that run the same training pipeline
skill_gap_ai_dataset_2000_15_roles.csv
artifacts/
  skill_gap_random_forest.joblib  Trained model used by the app
  model_metrics.json            Evaluation output from training
  random_forest_confusion_matrix.csv
  random_forest_feature_importance.csv
employee_skill_dataset.csv      Second dataset (140 employees) used in the notebooks
notebooks/
  SkillGap_AI_Complete_Colab_Analysis.ipynb  EDA, 7 classifiers and 3 regressors (Units 1-2)
  SkillGap_AI_Units1to5_Analysis.ipynb      Full algorithm comparison (Units 1-5)
templates/index.html            Web page template
static/style.css                Styling
```

## Run it locally

Use Python 3.10 or later.

```bash
python -m pip install -r requirements.txt
python app.py                        # then open http://127.0.0.1:5000
# optional: python train_skill_gap_model.py  retrains the model and rewrites artifacts/
```

Prediction from the command line:

```bash
python predict_skill_gap.py --demo
```

## Notes

- `Recommended_Training` and `Training_Priority` are display-layer mappings and never model inputs, which avoids target leakage.
- The app does not retrain the model or modify the dataset at prediction time.
- Accuracy is limited by how much signal the 13 features carry. Adding role context is the main lever for improving it.
