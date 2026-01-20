# Loan Approval Predictor

## What This Script Does

This script predicts whether a loan application should be approved or rejected based on applicant details like income, loan amount, credit history, and education. It uses a **Random Forest Classifier**, a robust machine learning algorithm suitable for tabular data. The script demonstrates the full data science workflow: handling missing data, encoding categories, training a model, and explaining the results.

## How It Works

1. **Data Handling**:
   - Attempts to load a dataset from a URL. If it fails, it generates a realistic **synthetic dataset** locally.
   - **Preprocessing**: Cleans the data by dropping empty rows and calculating `TotalIncome`.
   - **Encoding**: Converts text categories (like "Graduate", "Urban") into numbers using One-Hot Encoding (pd.get_dummies).

2. **Model Training**:
   - Splits data into Training (80%) and Test (20%) sets.
   - Trains a `RandomForestClassifier` to map the input features to the target (`Loan_Status`).

3. **Evaluation**:
   - Calculates overall accuracy.
   - Generates a **Classification Report** (Precision, Recall, F1-Score).
   - Plots a **Confusion Matrix** (`confusion_matrix.png`) to show how many approvals/rejections were correctly identified.

4. **Interpretability**:
   - Plots **Feature Importance** (`feature_importance.png`) to show which factors (e.g., Credit History vs. Income) mattered most for the decision.
   - Runs a specific sample prediction and prints the probability of approval.

## Dependencies

- `pandas` (data manipulation)
- `numpy` (math)
- `matplotlib` & `seaborn` (visualization)
- `scikit-learn` (machine learning models)

## Setup Steps

1. **Install Python**: Ensure Python 3 is installed.

2. **Install Dependencies**:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```

3. **Download the Script**: Place `loan_approval_predictor.py` in your folder.

## How to Test It Locally

1. Open your terminal.

2. Navigate to the folder:
   ```bash
   cd Desktop/VELSYNC_AIML_INTERNSHIP/VELSYNC_AIML_04
   ```

3. Run the script:
   ```bash
   python loan_approval_predictor.py
   ```

## Expected Output

1. **Console Output**:
   - "Model Accuracy: 98.33%" (or similar).
   - A detailed text report showing precision/recall stats.
   - A sample prediction showing the input data and the final decision (Approved/Rejected) with confidence percentage.

2. **Files Created**:
   - `confusion_matrix.png`: A heatmap showing correct vs incorrect predictions.
   - `feature_importance.png`: A bar chart showing the most influential factors (usually Credit History is #1).

3. **Popup Windows**: Two plot windows will appear showing the matrix and the importance chart.
