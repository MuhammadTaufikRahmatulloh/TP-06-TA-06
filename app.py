from flask import Flask, request, render_template
import joblib
import pandas as pd
import os
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.impute import SimpleImputer


def train_and_save_model():
	# Train a simple model using existing diabetes_dataset.csv by mapping available columns
	csv_path = 'diabetes_dataset.csv'
	if not os.path.exists(csv_path):
		raise FileNotFoundError("diabetes_model.pkl tidak ditemukan dan dataset 'diabetes_dataset.csv' juga tidak ada untuk melatih model.")

	df = pd.read_csv(csv_path)
	required_target = 'diagnosed_diabetes'
	if required_target not in df.columns:
		raise ValueError("Kolom target 'diagnosed_diabetes' tidak ditemukan pada dataset.")

	# Map to Pima-style fields used by the form; fallback to 0 bila tidak ada di dataset
	train_df = pd.DataFrame()
	train_df['Pregnancies'] = 0
	train_df['Glucose'] = df.get('glucose_fasting', pd.Series([0]*len(df)))
	train_df['BloodPressure'] = df.get('diastolic_bp', pd.Series([0]*len(df)))
	train_df['SkinThickness'] = 0
	train_df['Insulin'] = df.get('insulin_level', pd.Series([0]*len(df)))
	train_df['BMI'] = df.get('bmi', pd.Series([0]*len(df)))
	train_df['DiabetesPedigreeFunction'] = 0.0
	train_df['Age'] = df.get('age', pd.Series([0]*len(df)))

	y = df[required_target].astype(int)
	X_train, X_test, y_train, y_test = train_test_split(train_df, y, test_size=0.2, random_state=42, stratify=y if y.nunique()==2 else None)

	pipe = Pipeline([
		('imputer', SimpleImputer(strategy='median')),
		('scaler', StandardScaler()),
		('clf', LogisticRegression(max_iter=1000, n_jobs=None))
	])
	pipe.fit(X_train, y_train)

	# Evaluate (best-effort; ignore failures)
	try:
		proba = pipe.predict_proba(X_test)[:, 1]
		auc = float(roc_auc_score(y_test, proba))
		report = classification_report(y_test, (proba>=0.5).astype(int))
	except Exception:
		auc = None
		report = ""

	joblib.dump(pipe, 'diabetes_model.pkl')
	joblib.dump({'auc': auc, 'report': report, 'features': list(train_df.columns)}, 'diabetes_model_info.pkl')
	return pipe

app = Flask(__name__)

# Load model (auto-train if missing)
try:
	model = joblib.load('diabetes_model.pkl')
	model_info = joblib.load('diabetes_model_info.pkl')
except Exception:
	model = train_and_save_model()
	try:
		model_info = joblib.load('diabetes_model_info.pkl')
	except Exception:
		model_info = {}

@app.route('/')
def home():
	return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
	# Get form data
	data = {
		'Pregnancies': float(request.form['pregnancies']),
		'Glucose': float(request.form['glucose']),
		'BloodPressure': float(request.form['bloodpressure']),
		'SkinThickness': float(request.form['skinthickness']),
		'Insulin': float(request.form['insulin']),
		'BMI': float(request.form['bmi']),
		'DiabetesPedigreeFunction': float(request.form['dpf']),
		'Age': float(request.form['age'])
	}

	# Create DataFrame
	df = pd.DataFrame([data])
	# ensure same feature order as training
	try:
		features = model_info.get('features') if isinstance(model_info, dict) else None
		if features:
			df = df[features]
	except Exception:
		pass

	# Predict
	prediction = model.predict(df)[0]
	proba = model.predict_proba(df)[0]
	result = {
		'prediction': 'Diabetes' if prediction == 1 else 'Tidak Diabetes',
		'proba_no': round(proba[0] * 100, 2),
		'proba_yes': round(proba[1] * 100, 2)
	}

	return render_template('result.html', result=result)

if __name__ == '__main__':
	app.run(debug=True)


