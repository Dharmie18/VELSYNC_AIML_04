import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("Loading Loan Approval Dataset...")

# Load dataset from public URL
url = "https://raw.githubusercontent.com/Dharmie18/AI-ML-Internship/main/loan_data.csv"
# But if that fails, we'll use a backup synthetic version below

try:
    df = pd.read_csv(url)
    print("Loaded real-world loan dataset.")
except:
    print("Using synthetic loan dataset...")
    # Create synthetic but realistic loan data
    np.random.seed(42)
    n = 600
    df = pd.DataFrame({
        'ApplicantIncome': np.random.randint(2000, 80000, n),
        'CoapplicantIncome': np.random.randint(0, 40000, n),
        'LoanAmount': np.random.randint(10, 500, n) * 1000,
        'Credit_History': np.random.choice([0.0, 1.0], n, p=[0.3, 0.7]),
        'Education': np.random.choice(['Graduate', 'Not Graduate'], n),
        'Self_Employed': np.random.choice(['No', 'Yes'], n, p=[0.8, 0.2]),
        'Property_Area': np.random.choice(['Urban', 'Rural', 'Semiurban'], n)
    })
    # Generate target based on logic: good credit + high income → approve
    df['Loan_Status'] = (
        (df['Credit_History'] == 1) &
        (df['ApplicantIncome'] > 30000) &
        (df['LoanAmount'] < 300000)
    ).astype(int)
    df['Loan_Status'] = df['Loan_Status'].replace({1: 'Y', 0: 'N'})

# Preprocessing
df = df.dropna()  # Remove missing values
df['TotalIncome'] = df['ApplicantIncome'] + df['CoapplicantIncome']

# Encode categorical variables
df_encoded = pd.get_dummies(df, columns=['Education', 'Self_Employed', 'Property_Area'], drop_first=True)

# Prepare features and target
X = df_encoded.drop(['Loan_Status'], axis=1)
y = df_encoded['Loan_Status'].map({'Y': 1, 'N': 0})  # 1 = Approved, 0 = Rejected

print(f"Dataset shape: {X.shape}")
print(f"Approved loans: {y.sum()} | Rejected: {len(y) - y.sum()}")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)
print(f"\n Model Accuracy: {accuracy:.2%}")

print("\n Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Rejected', 'Approved']))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Rejected', 'Approved'],
            yticklabels=['Rejected', 'Approved'])
plt.title('Confusion Matrix: Loan Approval Prediction')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.show()

# Feature Importance
importances = model.feature_importances_
features = X.columns
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(10, 6))
plt.title("Feature Importance in Loan Approval")
plt.bar(range(10), importances[indices[:10]], align="center")
plt.xticks(range(10), [features[i] for i in indices[:10]], rotation=45, ha='right')
plt.tight_layout()
plt.savefig('feature_importance.png')
plt.show()

# Example prediction
sample_applicant = X_test.iloc[0].values.reshape(1, -1)
pred = model.predict(sample_applicant)[0]
prob = model.predict_proba(sample_applicant)[0]

print(f"\nSample Prediction:")
print(f"Input: {dict(zip(X.columns, X_test.iloc[0]))}")
print(f"Prediction: {'Approved.' if pred == 1 else 'Rejected.'}")
print(f"Confidence: {prob[1]:.2%} chance of approval")

print("\n Task 4 Complete! Loan approval predictor trained and evaluated.")