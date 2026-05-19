import os
import pandas as pd

participants_dir = "data/participants"
splits_dir = "data/splits"
split_files = [
    "train_split_Depression_AVEC2017.csv",
    "dev_split_Depression_AVEC2017.csv",
    "test_split_Depression_AVEC2017.csv"
]

# 1. List already downloaded participants
downloaded = set()
if os.path.exists(participants_dir):
    for fname in os.listdir(participants_dir):
        if fname.endswith("_AUDIO.wav") or fname.endswith("_P.zip"):
            pid = fname.split("_")[0]
            downloaded.add(pid)
else:
    print(f"Participants directory not found: {participants_dir}")

# 2. List all participants in splits
split_participants = {}
all_needed = set()
for split_file in split_files:
    path = os.path.join(splits_dir, split_file)
    if os.path.exists(path):
        df = pd.read_csv(path)
        # Handle case-insensitive column names
        df.columns = df.columns.str.lower()
        if 'participant_id' in df.columns:
            ids = set(str(pid) for pid in df['participant_id'])
            split_participants[split_file] = ids
            all_needed.update(ids)
        else:
            print(f"File {split_file} does not have a 'participant_id' column.")
    else:
        print(f"Split file not found: {split_file}")

# 3. Compute missing participants
missing = all_needed - downloaded

print("\nParticipants already downloaded ({}):".format(len(downloaded)))
print(sorted(downloaded))

print("\nParticipants needed for the project ({}):".format(len(all_needed)))
print(sorted(all_needed))

print("\nParticipants missing ({}):".format(len(missing)))
print(sorted(missing))

# Optional: Show missing for each split
for split_file, ids in split_participants.items():
    missing_split = ids - downloaded
    print(f"\nMissing in {split_file} ({len(missing_split)}):")
    print(sorted(missing_split)) 