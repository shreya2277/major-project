import pandas as pd
import numpy as np
from scipy.io import arff
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import os

def get_project_root():
    """
    Get the absolute path to the project root directory
    """
    # Get the directory containing this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Go up one level to the project root
    project_root = os.path.dirname(script_dir)
    return project_root

def load_arff_data(file_path):
    """
    Load ARFF dataset and convert to pandas DataFrame
    """
    try:
        print(f"Attempting to load file from: {os.path.abspath(file_path)}")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
            
        data, meta = arff.loadarff(file_path)
        df = pd.DataFrame(data)
        print(f"Successfully loaded data with shape: {df.shape}")
        print("\nFirst few rows of the data:")
        print(df.head())
        print("\nColumns in the dataset:")
        print(df.columns.tolist())
        return df
    except Exception as e:
        print(f"Error loading data: {str(e)}")
        raise

def preprocess_data(df):
    """
    Preprocess the data by handling categorical variables and missing values
    """
    # Convert target variable to binary (0/1)
    df['Class/ASD'] = df['Class/ASD'].map({b'YES': 1, b'NO': 0})
    
    # Handle categorical variables
    categorical_cols = df.select_dtypes(include=['object']).columns
    le = LabelEncoder()
    
    for col in categorical_cols:
        if col != 'Class/ASD':  # Skip the target variable
            df[col] = le.fit_transform(df[col].astype(str))
    
    # Handle missing values
    df = df.fillna(df.mode().iloc[0])
    
    return df

def extract_features(df):
    """
    Extract features and prepare for model training
    """
    # Separate features and target
    X = df.drop('Class/ASD', axis=1)
    y = df['Class/ASD']
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    return X_train, X_test, y_train, y_test

def train_model(X_train, y_train):
    """
    Train a Random Forest classifier
    """
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    """
    Evaluate the model and print performance metrics
    """
    y_pred = model.predict(X_test)
    
    print("\nModel Performance Metrics:")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Feature importance plot
    feature_importance = pd.DataFrame({
        'feature': X_test.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x='importance', y='feature', data=feature_importance.head(10))
    plt.title('Top 10 Most Important Features')
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    plt.close()

def main():
    try:
        # Load data
        print("\n=== Starting Feature Extraction Process ===")
        # Get the project root directory and construct the data path
        project_root = get_project_root()
        data_path = os.path.join(project_root, 'data', 'uci', 'Autism-Adult-Data.arff')
        print(f"Loading dataset from: {data_path}...")
        df = load_arff_data(data_path)
        
        # Preprocess data
        print("\n=== Preprocessing Data ===")
        print("Preprocessing data...")
        df = preprocess_data(df)
        print("\nData after preprocessing:")
        print(df.head())
        
        # Extract features
        print("\n=== Feature Extraction ===")
        print("Extracting features...")
        X_train, X_test, y_train, y_test = extract_features(df)
        print(f"\nTraining set shape: {X_train.shape}")
        print(f"Test set shape: {X_test.shape}")
        
        # Train model
        print("\n=== Model Training ===")
        print("Training model...")
        model = train_model(X_train, y_train)
        
        # Evaluate model
        print("\n=== Model Evaluation ===")
        print("Evaluating model...")
        evaluate_model(model, X_test, y_test)
        
    except Exception as e:
        print(f"\nError in main process: {str(e)}")
        raise

if __name__ == "__main__":
    main() 