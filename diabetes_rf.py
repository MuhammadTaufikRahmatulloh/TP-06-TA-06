# =========================================
# Prediksi Diabetes dengan Random Forest
# =========================================
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import LabelEncoder

# 1. Baca dataset
data = pd.read_csv("diabetes_dataset.csv")
print("===== Data Awal =====")
print(data.head())

# 2. Exploratory Data Analysis (EDA)
print("\n===== Informasi Dataset =====")
print(data.info())
print("\n===== Statistik Deskriptif =====")
print(data.describe())
print("\n===== Cek Missing Values =====")
print(data.isnull().sum())

# Visualisasi distribusi fitur
plt.figure(figsize=(12, 8))
data.hist(bins=20, figsize=(12, 8))
plt.tight_layout()
plt.savefig('static/histograms.png')
plt.close()

# Korelasi antar fitur (hanya numerik)
numeric_data = data.select_dtypes(include=[float, int])
plt.figure(figsize=(10, 8))
sns.heatmap(numeric_data.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.savefig('static/correlation_heatmap.png')
plt.close()

# 3. Pisahkan fitur dan target
X = data.drop(columns=["diagnosed_diabetes"])  # kolom target adalah 'diagnosed_diabetes'
y = data["diagnosed_diabetes"]

# 4. Preprocessing
# Encoding categorical variables
categorical_cols = ['gender', 'ethnicity', 'education_level', 'income_level', 'employment_status', 'smoking_status', 'diabetes_stage']
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le

# 5. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nTraining set: {X_train.shape}, Test set: {X_test.shape}")

# 6. Model Training
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
print("\nModel Random Forest telah dilatih.")

# 7. Prediksi dan Evaluasi
y_pred = rf_model.predict(X_test)
y_pred_proba = rf_model.predict_proba(X_test)[:, 1]

print("\n===== Classification Report =====")
class_report = classification_report(y_test, y_pred)
print(class_report)

print("\n===== Confusion Matrix =====")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Visualisasi Confusion Matrix
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No Diabetes', 'Diabetes'], yticklabels=['No Diabetes', 'Diabetes'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('static/confusion_matrix.png')
plt.close()

# ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6, 4))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.savefig('static/roc_curve.png')
plt.close()

# Feature Importance
feature_importances = rf_model.feature_importances_
features = X.columns
plt.figure(figsize=(10, 6))
sns.barplot(x=feature_importances, y=features)
plt.title('Feature Importances')
plt.xlabel('Importance')
plt.ylabel('Features')
plt.savefig('static/feature_importances.png')
plt.close()

# Save results to a dictionary for web app
results = {
    'class_report': class_report,
    'confusion_matrix': cm.tolist(),
    'roc_auc': roc_auc,
    'training_shape': X_train.shape,
    'test_shape': X_test.shape
}

# Expose variables for Flask
__all__ = ['rf_model', 'label_encoders', 'class_report', 'cm', 'roc_auc', 'X_train', 'X_test']
