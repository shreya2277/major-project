import os
import numpy as np
import pandas as pd
import librosa
import librosa.feature
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings
import joblib
from collections import Counter

class DAICWOZFeatureExtractor:
    def __init__(self, base_dir):
        """
        Initialize the DAIC-WOZ feature extractor
        
        Args:
            base_dir (str): Base directory containing the DAIC-WOZ dataset
        """
        self.base_dir = base_dir
        self.audio_dir = os.path.join(base_dir, 'data', 'participants')
        self.split_dir = os.path.join(base_dir, 'data', 'splits')  # Directory containing split files
        self.features = []
        self.participant_ids = []
        self.labels = []  # Store PHQ-8 scores
        self.split_info = {}  # Store split information (train/dev/test)
        self.phq_scores = {}  # Initialize PHQ-8 scores dictionary
        
        # Create splits directory if it doesn't exist
        os.makedirs(self.split_dir, exist_ok=True)
        
    def load_phq_scores(self):
        """Load PHQ-8 scores and split information from the AVEC2017 split files."""
        try:
            # Load split files that contain PHQ-8 scores
            split_files = {
                'train': 'train_split_Depression_AVEC2017.csv',
                'dev': 'dev_split_Depression_AVEC2017.csv',
                'test': 'test_split_Depression_AVEC2017.csv'  # Test file has different format
            }
            
            all_scores = []
            missing_splits = []
            
            for split_name, filename in split_files.items():
                split_path = os.path.join(self.split_dir, filename)
                if os.path.exists(split_path):
                    split_df = pd.read_csv(split_path)
                    
                    # Handle case-insensitive column names
                    split_df.columns = split_df.columns.str.lower()
                    
                    # Check for participant ID column (case-insensitive)
                    if 'participant_id' not in split_df.columns:
                        print(f"Error: {filename} must contain a 'Participant_ID' column")
                        continue
                    
                    # For train and dev files, we expect PHQ-8 scores
                    if split_name in ['train', 'dev']:
                        if 'phq8_score' not in split_df.columns:
                            print(f"Error: {filename} must contain a 'PHQ8_Score' column")
                            continue
                        
                        # Add scores and split information
                        for _, row in split_df.iterrows():
                            self.split_info[row['participant_id']] = split_name
                            all_scores.append((row['participant_id'], row['phq8_score']))
                    else:  # Test file only has participant IDs
                        for _, row in split_df.iterrows():
                            self.split_info[row['participant_id']] = split_name
                else:
                    missing_splits.append(filename)
            
            if not all_scores:
                print("Error: No PHQ-8 scores found in train or dev split files")
                return False
            
            # Create mapping of participant ID to PHQ-8 score
            self.phq_scores = dict(all_scores)
            print(f"Loaded PHQ-8 scores for {len(self.phq_scores)} participants")
            print(f"Split distribution: {pd.Series(self.split_info).value_counts().to_dict()}")
            
            if missing_splits:
                print(f"Warning: Missing split files: {', '.join(missing_splits)}")
                print("Participants without split information will be marked as 'unknown'")
            
            return True
                    
        except Exception as e:
            print(f"Error loading PHQ-8 scores: {str(e)}")
            return False
    
    def extract_audio_features(self, audio_path):
        """
        Extract comprehensive audio features from an audio file
        
        Args:
            audio_path (str): Path to the audio file
            
        Returns:
            dict: Dictionary of audio features
        """
        try:
            # Fixed feature dimensions
            n_mfcc = 13
            n_chroma = 12
            n_mels = 128

            # Load audio file
            y, sr = librosa.load(audio_path, sr=None)
            
            # Extract various audio features
            features = {}
            
            # MFCCs
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
            features['mfcc_mean'] = np.nan_to_num(np.mean(mfccs, axis=1))
            features['mfcc_std'] = np.nan_to_num(np.std(mfccs, axis=1))
            
            # Spectral features
            spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
            spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
            spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
            
            features['spectral_centroid_mean'] = float(np.nan_to_num(np.mean(spectral_centroid)))
            features['spectral_centroid_std'] = float(np.nan_to_num(np.std(spectral_centroid)))
            features['spectral_bandwidth_mean'] = float(np.nan_to_num(np.mean(spectral_bandwidth)))
            features['spectral_bandwidth_std'] = float(np.nan_to_num(np.std(spectral_bandwidth)))
            features['spectral_rolloff_mean'] = float(np.nan_to_num(np.mean(spectral_rolloff)))
            features['spectral_rolloff_std'] = float(np.nan_to_num(np.std(spectral_rolloff)))
            
            # Zero crossing rate
            zcr = librosa.feature.zero_crossing_rate(y)
            features['zcr_mean'] = float(np.nan_to_num(np.mean(zcr)))
            features['zcr_std'] = float(np.nan_to_num(np.std(zcr)))
            
            # Chroma features
            chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_chroma=n_chroma)
            features['chroma_mean'] = np.nan_to_num(np.mean(chroma, axis=1))
            features['chroma_std'] = np.nan_to_num(np.std(chroma, axis=1))
            
            # Mel spectrogram
            mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
            features['mel_spec_mean'] = np.nan_to_num(np.mean(mel_spec, axis=1))
            features['mel_spec_std'] = np.nan_to_num(np.std(mel_spec, axis=1))
            
            # Tempo and beat features
            tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
            features['tempo'] = float(np.nan_to_num(tempo))
            features['beat_count'] = int(len(beats))
            
            # Pitch features
            pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
            features['pitch_mean'] = float(np.nan_to_num(np.mean(pitches)))
            features['pitch_std'] = float(np.nan_to_num(np.std(pitches)))
            
            return features
            
        except Exception as e:
            print(f"Error processing audio {audio_path}: {str(e)}")
            return None
    
    def extract_visual_features(self, participant_id):
        features = {}
        base = os.path.join(self.audio_dir, f"{participant_id}")
        # Helper to load txt with header
        def load_txt_with_header(path):
            if os.path.exists(path):
                try:
                    df = pd.read_csv(path, sep=None, engine='python', skiprows=1, header=0)
                    return df.values
                except Exception as e:
                    print(f"Error reading {path}: {e}")
            return None
        # Helper to pad/truncate arrays
        def pad_or_truncate(arr, length):
            arr = np.nan_to_num(arr)
            if arr.shape[0] > length:
                return arr[:length]
            elif arr.shape[0] < length:
                return np.pad(arr, (0, length - arr.shape[0]), mode='constant')
            else:
                return arr
        # CLNF features (landmarks, usually 68)
        clnf_features_path = f"{base}_CLNF_features.txt"
        clnf_data = load_txt_with_header(clnf_features_path)
        landmark_len = 68
        if clnf_data is not None:
            mean = np.nan_to_num(np.mean(clnf_data, axis=0))
            std = np.nan_to_num(np.std(clnf_data, axis=0))
            features['clnf_mean'] = pad_or_truncate(mean, landmark_len)
            features['clnf_std'] = pad_or_truncate(std, landmark_len)
        else:
            features['clnf_mean'] = np.zeros(landmark_len)
            features['clnf_std'] = np.zeros(landmark_len)
        # CLNF AUs (usually 17)
        clnf_aus_path = f"{base}_CLNF_AUs.txt"
        aus_data = load_txt_with_header(clnf_aus_path)
        au_len = 17
        if aus_data is not None:
            mean = np.nan_to_num(np.mean(aus_data, axis=0))
            std = np.nan_to_num(np.std(aus_data, axis=0))
            features['aus_mean'] = pad_or_truncate(mean, au_len)
            features['aus_std'] = pad_or_truncate(std, au_len)
        else:
            features['aus_mean'] = np.zeros(au_len)
            features['aus_std'] = np.zeros(au_len)
        # CLNF gaze (usually 6)
        clnf_gaze_path = f"{base}_CLNF_gaze.txt"
        gaze_data = load_txt_with_header(clnf_gaze_path)
        gaze_len = 6
        if gaze_data is not None:
            mean = np.nan_to_num(np.mean(gaze_data, axis=0))
            std = np.nan_to_num(np.std(gaze_data, axis=0))
            features['gaze_mean'] = pad_or_truncate(mean, gaze_len)
            features['gaze_std'] = pad_or_truncate(std, gaze_len)
        else:
            features['gaze_mean'] = np.zeros(gaze_len)
            features['gaze_std'] = np.zeros(gaze_len)
        # CLNF pose (usually 6)
        clnf_pose_path = f"{base}_CLNF_pose.txt"
        pose_data = load_txt_with_header(clnf_pose_path)
        pose_len = 6
        if pose_data is not None:
            mean = np.nan_to_num(np.mean(pose_data, axis=0))
            std = np.nan_to_num(np.std(pose_data, axis=0))
            features['pose_mean'] = pad_or_truncate(mean, pose_len)
            features['pose_std'] = pad_or_truncate(std, pose_len)
        else:
            features['pose_mean'] = np.zeros(pose_len)
            features['pose_std'] = np.zeros(pose_len)
        return features
    
    def extract_transcript_features(self, participant_id):
        """Extract features from transcript files."""
        features = {}
        transcript_path = os.path.join(self.audio_dir, f"{participant_id}_TRANSCRIPT.csv")
        
        if not os.path.exists(transcript_path):
            print(f"Warning: No transcript file found for participant {participant_id}")
            return features
            
        try:
            # Read the transcript file with tab separator and no header
            transcript_df = pd.read_csv(transcript_path, 
                                      sep='\t',
                                      names=['start_time', 'stop_time', 'speaker', 'text'],
                                      encoding='utf-8',
                                      dtype={'start_time': float, 'stop_time': float},
                                      skiprows=1)
            
            # Filter for participant speech
            participant_speech = transcript_df[transcript_df['speaker'] == 'Participant']
            
            if len(participant_speech) == 0:
                print(f"Warning: No participant speech found for {participant_id}")
                return features
            
            # Calculate speech duration
            speech_duration = (participant_speech['stop_time'] - participant_speech['start_time']).sum()
            
            # Number of speech segments
            num_segments = len(participant_speech)
            
            # Average segment duration
            avg_segment_duration = speech_duration / num_segments if num_segments > 0 else 0
            
            # Word count and vocabulary features
            all_words = ' '.join(participant_speech['text'].fillna('')).lower().split()
            word_count = len(all_words)
            unique_words = len(set(all_words))
            vocabulary_richness = unique_words / word_count if word_count > 0 else 0
            
            # Response latency (time between segments)
            if len(participant_speech) > 1:
                response_latencies = participant_speech['start_time'].diff().dropna()
                avg_response_latency = response_latencies.mean()
            else:
                avg_response_latency = 0
            
            # Filler words and pauses
            filler_words = ['um', 'uh', 'er', 'ah', 'like', 'you know', 'sort of', 'kind of']
            filler_count = sum(1 for word in all_words if word in filler_words)
            filler_ratio = filler_count / word_count if word_count > 0 else 0
            
            # Additional features
            # Speech rate (words per minute)
            speech_rate = (word_count / speech_duration) * 60 if speech_duration > 0 else 0
            
            # Pause features
            pauses = transcript_df[transcript_df['speaker'] != 'Participant']
            avg_pause_duration = (pauses['stop_time'] - pauses['start_time']).mean() if len(pauses) > 0 else 0
            
            # Store features
            features.update({
                'speech_duration': speech_duration,
                'num_speech_segments': num_segments,
                'avg_segment_duration': avg_segment_duration,
                'word_count': word_count,
                'unique_words': unique_words,
                'vocabulary_richness': vocabulary_richness,
                'avg_response_latency': avg_response_latency,
                'filler_count': filler_count,
                'filler_ratio': filler_ratio,
                'speech_rate': speech_rate,
                'avg_pause_duration': avg_pause_duration
            })
            
        except Exception as e:
            print(f"Error processing transcript for participant {participant_id}: {str(e)}")
            print(f"First few lines of transcript file:")
            try:
                with open(transcript_path, 'r', encoding='utf-8') as f:
                    print(''.join(f.readlines()[:5]))
            except Exception as read_error:
                print(f"Could not read file: {str(read_error)}")
        
        return features
    
    def process_participants(self):
        print("Processing participant data (flat structure)...")
        # Load PHQ-8 scores first
        if not self.load_phq_scores():
            print("\nError: Could not load PHQ-8 scores. Please ensure the following files exist:")
            print("1. data/splits/train_split_Depression_AVEC2017.csv")
            print("2. data/splits/dev_split_Depression_AVEC2017.csv")
            print("3. data/splits/test_split_Depression_AVEC2017.csv")
            print("\nProcessing will continue without labels...")
            self.phq_scores = {}  # Ensure it's empty
        
        # Get unique participant IDs from file prefixes
        files = os.listdir(self.audio_dir)
        participant_ids = sorted(set(f.split('_')[0] for f in files if f.endswith('_AUDIO.wav')))

        # Only keep participants with both audio and PHQ-8 score
        valid_participants = [pid for pid in participant_ids if str(pid).isdigit() and int(pid) in self.phq_scores]
        print(f"Participants with both audio and PHQ-8 scores: {valid_participants}")

        for participant_id in tqdm(valid_participants):
            # Audio
            audio_path = os.path.join(self.audio_dir, f"{participant_id}_AUDIO.wav")
            audio_features = self.extract_audio_features(audio_path) if os.path.exists(audio_path) else {}
            # Only use audio features for training
            all_features = audio_features
            
            if all_features:
                feature_values = []
                for key in sorted(all_features.keys()):
                    if isinstance(all_features[key], np.ndarray):
                        feature_values.extend(all_features[key])
                    else:
                        feature_values.append(all_features[key])
                
                self.features.append(feature_values)
                self.participant_ids.append(participant_id)
                self.labels.append(self.phq_scores[int(participant_id)])
        
        if len(self.participant_ids) < 10:
            print(f"\nWARNING: Proceeding with a tiny dataset ({len(self.participant_ids)} participants).\n (This is a prototype or experimental mode.)\n (If you are building a production (or official) model, please download (or re-download) a larger (or complete) dataset.)")
        if len(self.participant_ids) == 0:
            print("\nERROR: No participants with both audio and PHQ-8 scores available. Exiting (or raising an error).\n (Please download (or re-download) participants (or PHQ-8 scores) and re-run.)")
            exit()
    
    def prepare_features(self):
        """
        Prepare the extracted features for model training
        
        Returns:
            tuple: (feature_matrix, participant_ids)
        """
        # Convert to numpy array
        X = np.array(self.features)
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        return X_scaled, self.participant_ids
    
    def save_features(self, output_path):
        """
        Save extracted features to a CSV file
        
        Args:
            output_path (str): Path to save the features
        """
        # Create feature names
        feature_names = []
        if len(self.features) > 0:
            feature_names = [f'feature_{i}' for i in range(len(self.features[0]))]
        
        # Create DataFrame
        features_df = pd.DataFrame(self.features, columns=feature_names)
        features_df['participant_id'] = self.participant_ids
        
        # Add labels if available
        if any(label is not None for label in self.labels):
            features_df['phq8_score'] = self.labels
            features_df['split'] = [self.split_info.get(pid, 'unknown') for pid in self.participant_ids]
            # Add binary depression label (PHQ-8 >= 10 indicates depression)
            features_df['depression_label'] = features_df['phq8_score'].apply(
                lambda x: 1 if x is not None and x >= 10 else (0 if x is not None else None)
            )
            
            # Print dataset statistics
            print("\nDataset Statistics:")
            print(f"Total samples: {len(features_df)}")
            print(f"Samples with PHQ-8 scores: {features_df['phq8_score'].notna().sum()}")
            print("\nSplit distribution:")
            print(features_df['split'].value_counts())
            print("\nDepression label distribution:")
            print(features_df['depression_label'].value_counts(dropna=False))
            print("\nPHQ-8 score statistics:")
            print(features_df['phq8_score'].describe())
        else:
            print("\nWarning: No PHQ-8 scores available. Features saved without labels.")
        
        # Save to CSV
        features_df.to_csv(output_path, index=False)
        print(f"\nFeatures saved to {output_path}")

def visualize_and_evaluate(features_df):
    # Only use rows with valid labels
    valid = features_df['depression_label'].notna()
    X = features_df.loc[valid, features_df.columns.str.startswith('feature_')].values
    y = features_df.loc[valid, 'depression_label'].astype(int).values

    if len(np.unique(y)) < 2:
        print("Not enough classes for classification. Skipping visualization.")
        return

    # Simple train/test split
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot()
    plt.title("Confusion Matrix")
    plt.savefig("confusion_matrix.png")
    plt.show()

    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Feature Importance
    importances = clf.feature_importances_
    indices = np.argsort(importances)[::-1][:10]
    plt.figure(figsize=(10, 6))
    plt.title("Top 10 Feature Importances")
    plt.bar(range(10), importances[indices], align="center")
    plt.xticks(range(10), [f"feature_{i}" for i in indices], rotation=45)
    plt.tight_layout()
    plt.savefig("feature_importance.png")
    plt.show()

def train_and_save_audio_model(X, y):
    clf = RandomForestClassifier(random_state=42)
    class_counts = Counter(y)
    min_class_count = min(class_counts.values())
    cv_folds = min(5, min_class_count)
    if cv_folds < 2:
        print("Not enough samples for cross-validation. Training without CV.")
        clf.fit(X, y)
    else:
        scores = cross_val_score(clf, X, y, cv=cv_folds, scoring='accuracy')
        print(f'Audio Model {cv_folds}-Fold CV Accuracy:', scores.mean())
        clf.fit(X, y)
    model_path = 'audio_asd_model.pkl'
    joblib.dump(clf, model_path)
    print(f'Audio model saved as {model_path}')
    if os.path.exists(model_path):
        print(f'Model file exists at: {os.path.abspath(model_path)}')
    else:
        print('Warning: Model file was not created!')

def main():
    # Initialize feature extractor with the project root directory
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    extractor = DAICWOZFeatureExtractor(base_dir)
    
    # Process participants and extract features
    extractor.process_participants()
    
    # Save features
    output_path = os.path.join(base_dir, 'data', 'processed', 'daic_woz_features.csv')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    extractor.save_features(output_path)
    
    print("\nFeature extraction completed!")
    print(f"Total participants processed: {len(extractor.participant_ids)}")
    print(f"Total features extracted: {len(extractor.features[0]) if extractor.features else 0}")

    # Visualization and evaluation (with check for "depression_label")
    try:
        features_df = pd.read_csv(output_path)
        if "depression_label" not in features_df.columns:
            print("\nWarning: 'depression_label' column not found. Skipping visualization.")
        else:
            visualize_and_evaluate(features_df)
    except Exception as e:
        print(f"Visualization/Evaluation failed: {e}")

    # Prepare features and labels for model training
    X, participant_ids = extractor.prepare_features()
    y = [label for label in extractor.labels if label is not None]
    if len(y) == len(X):
        train_and_save_audio_model(X, y)
    else:
        print('Mismatch between number of features and labels. Skipping model training.')

if __name__ == "__main__":
    main() 