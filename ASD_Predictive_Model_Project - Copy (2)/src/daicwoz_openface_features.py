import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score
import joblib

# Directory containing processed OpenFace CSVs
openface_dir = '../data/participants_openface/'
if not os.path.exists(openface_dir):
    print(f"Error: The directory '{openface_dir}' does not exist. Please create it and add your OpenFace processed CSV files.")
    exit(1)
splits_dir = '../data/splits'
if not os.path.exists(splits_dir):
    print(f"Error: The directory '{splits_dir}' does not exist. Please create it and add your split CSV files.")
    exit(1)
# Find the first CSV file in the splits directory
split_files = [f for f in os.listdir(splits_dir) if f.endswith('.csv')]
if split_files:
    phq8_scores_path = os.path.join(splits_dir, split_files[0])
    print('Using PHQ-8 scores file:', phq8_scores_path)
else:
    raise FileNotFoundError('No CSV split file found in data/splits/')

# Load PHQ-8 scores
phq8_df = pd.read_csv(phq8_scores_path)
phq8_df.columns = phq8_df.columns.str.lower()
phq8_map = dict(zip(phq8_df['participant_id'].astype(str), phq8_df['phq8_score']))

# Features to aggregate
feature_cols = ['AU06_r', 'gaze_angle_x', 'pose_Tz']

X, y, pids = [], [], []
for fname in os.listdir(openface_dir):
    if fname.endswith('processed.csv'):
        pid = fname.split('_')[0]
        fpath = os.path.join(openface_dir, fname)
        df = pd.read_csv(fpath)
        feats = [df[col].mean() for col in feature_cols if col in df.columns]
        if len(feats) == len(feature_cols) and pid in phq8_map:
            X.append(feats)
            y.append(1 if phq8_map[pid] >= 10 else 0)
            pids.append(pid)

X = np.array(X)
y = np.array(y)

# Train/test split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

clf = RandomForestClassifier(random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print('Depression Classifier Results:')
print(classification_report(y_test, y_pred))
print('Confusion Matrix:\n', confusion_matrix(y_test, y_pred))

# Train and save video model
if len(y) == len(X):
    clf_video = RandomForestClassifier(random_state=42)
    scores = cross_val_score(clf_video, X, y, cv=5, scoring='accuracy')
    print('Video Model 5-Fold CV Accuracy:', scores.mean())
    clf_video.fit(X, y)
    joblib.dump(clf_video, 'video_asd_model.pkl')
    print('Video model saved as video_asd_model.pkl')
else:
    print('Mismatch between number of features and labels. Skipping video model training.') 