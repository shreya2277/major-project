import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

# Load ABIDE phenotypic data
print('Current working directory:', os.getcwd())
print('Files in data/abide:', os.listdir(os.path.abspath('../data/abide')))
csv_path = os.path.abspath('../data/abide/Phenotypic_V1_0b.csv')
print('Trying to load:', csv_path)
df = pd.read_csv(csv_path)

# Print available columns
print('Columns in the CSV:', df.columns.tolist())

# Desired features
desired_features = [
    'AGE_AT_SCAN', 'SEX', 'FIQ', 'ADOS_TOTAL', 'SCQ_TOTAL', 'SITE_ID', 'MEDICATION', 'DX_GROUP'
]
# Use only features that exist in the DataFrame
features = [col for col in desired_features if col in df.columns]
print('Using features:', features)
df = df[features]

# Handle missing values
num_cols = ['AGE_AT_SCAN', 'FIQ', 'ADOS_TOTAL', 'SCQ_TOTAL']
cat_cols = [col for col in ['SEX', 'SITE_ID', 'MEDICATION'] if col in df.columns]
print('Categorical columns used for imputation:', cat_cols)

# Impute numerics with mean
num_imputer = SimpleImputer(strategy='mean')
df[num_cols] = num_imputer.fit_transform(df[num_cols])

# Impute categoricals with most frequent
cat_imputer = SimpleImputer(strategy='most_frequent')
if cat_cols:
    df[cat_cols] = cat_imputer.fit_transform(df[cat_cols])

# Encode categorical features
df['SEX'] = df['SEX'].map({1: 1, 2: 0})  # 1=male, 2=female
for col in ['SITE_ID', 'MEDICATION']:
    if col in df.columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))

# Target variable
df['label'] = df['DX_GROUP'].map({1: 1, 2: 0})

# Features and target
X = df.drop(['DX_GROUP', 'label'], axis=1)
y = df['label']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Balance classes with SMOTE
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X_scaled, y)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42, stratify=y_res)

# Try different classifiers
models = {
    'RandomForest': RandomForestClassifier(random_state=42),
    'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
    'SVM': SVC(kernel='rbf', probability=True, random_state=42),
    'GradientBoosting': GradientBoostingClassifier(random_state=42)
}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f'\n{name} Results:')
    print(classification_report(y_test, y_pred))
    print('Confusion Matrix:\n', confusion_matrix(y_test, y_pred))

# Hyperparameter tuning for RandomForest
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5]
}
grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=3, scoring='accuracy')
grid.fit(X_train, y_train)
print('\nBest RandomForest Params:', grid.best_params_)
print('Best CV Score:', grid.best_score_)

# Feature importance plot for best RandomForest
importances = grid.best_estimator_.feature_importances_
feat_names = X.columns
indices = np.argsort(importances)[::-1][:10]
plt.figure(figsize=(10, 6))
sns.barplot(x=importances[indices], y=feat_names[indices])
plt.title('Top 10 Feature Importances (RandomForest)')
plt.tight_layout()
plt.show()

# Train and save tabular model
if len(y) == len(X):
    clf_tab = RandomForestClassifier(random_state=42)
    scores = cross_val_score(clf_tab, X, y, cv=5, scoring='accuracy')
    print('Tabular Model 5-Fold CV Accuracy:', scores.mean())
    clf_tab.fit(X, y)
    joblib.dump(clf_tab, 'tabular_asd_model.pkl')
    print('Tabular model saved as tabular_asd_model.pkl')
else:
    print('Mismatch between number of features and labels. Skipping tabular model training.') 