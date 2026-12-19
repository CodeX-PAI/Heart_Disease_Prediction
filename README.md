# 🫀 Heart Disease Prediction

A machine learning project that predicts whether a patient has heart disease, using 13 simple medical measurements such as age, cholesterol and blood pressure.

**Course:** Programming for AI  |  **Organization:** CodeX-PAI

> This is a classroom project. It is not a medical tool and cannot replace a doctor.

---

## 📌 What this project does

1. Reads patient data from a file.
2. Cleans the data and splits it into a **training set** (80%) and a **test set** (20%).
3. Builds one **scikit-learn Pipeline**: it scales the numbers, then trains a **Random Forest** model.
4. Finds the best model settings with **GridSearchCV** (5-fold cross-validation).
5. Checks the final model on the test set and saves it as a file.
6. Shows everything in a small **Streamlit dashboard** where you can try your own prediction.

---

## 📊 The data

We use the **Cleveland Heart Disease** dataset from the UCI Machine Learning Repository.

| Item | Details |
|---|---|
| Patients | 303 in the original file |
| Measurements | 13 per patient, plus 1 target column |
| Missing values | 6 patients had a missing value (`?`), so we removed them |
| Patients used | 297 |
| Target | 0 = no heart disease, 1 = heart disease (original values 1 to 4 became 1) |
| Train / test split | 80% / 20% (237 and 60 patients), `random_state=42`, stratified |

---

## 🔄 How it works

| Step | File | What happens |
|---|---|---|
| 1 | `data_prep.py` | Loads `heart.csv`, removes missing rows, fixes the target, splits the data |
| 2 | `train_pipeline.py` | Builds the Pipeline (StandardScaler + RandomForest) and tunes it with GridSearchCV |
| 3 | `evaluate.py` | Tests the best model on the test set and saves it as `heart_model.joblib` |
| 4 | `app.py` | Opens the dashboard |

**Why the test set stays untouched:** the model and the tuning only ever see the training data. The test set is used once, at the end, so the final score is honest.

---

## 📁 Project files

```
Heart_Disease_Prediction/
├── heart.csv              the dataset
├── data_prep.py           load, clean and split the data
├── train_pipeline.py      Pipeline and GridSearchCV
├── evaluate.py            test the model and save it
├── app.py                 Streamlit dashboard
├── heart_model.joblib     the saved model
├── requirements.txt       the Python packages needed
└── README.md              this file
```

---

## 🚀 How to run it

**1. Install Python** (version 3.9 or newer) from [python.org](https://www.python.org/downloads/).

**2. Download the project**
```
git clone https://github.com/CodeX-PAI/Heart_Disease_Prediction.git
cd Heart_Disease_Prediction
```

**3. Install the packages**
```
pip install -r requirements.txt
```

**4. Run the steps in order**
```
python data_prep.py
python train_pipeline.py
python evaluate.py
```

**5. Open the dashboard**
```
python -m streamlit run app.py
```
Your browser will open the dashboard. If it does not, go to `http://localhost:8501`.

> On Windows, if `python` or `pip` is not recognized, use `py` and `py -m pip` instead.

---

## 🖥️ The dashboard

The dashboard has three tabs:

- **Explore the data:** charts of healthy and sick patients and how each measurement compares.
- **Model results:** accuracy, F1-score, precision, recall, right and wrong predictions, and which measurements matter most.
- **Try a prediction:** type in a patient's values and get a prediction with a probability.

---

## 📈 Results

| Measure | Test set score |
|---|---|
| Accuracy | _fill in after running `evaluate.py`_ |
| F1-Score | _fill in after running `evaluate.py`_ |

We report F1-Score next to accuracy because the two groups (healthy and sick) are not exactly the same size.

---

## 🛠️ Tools used

Python · pandas · scikit-learn · joblib · Streamlit · Git and GitHub

---

## 👩‍💻 Team

| Member | Name | Work |
|---|---|---|
| 1 | Inshra Imran | Data loading, cleaning and the train/test split |
| 2 | Sheema Awais | Pipeline and hyperparameter tuning |
| 3 | Maira Khan | Evaluation, saving the model and the dashboard |
