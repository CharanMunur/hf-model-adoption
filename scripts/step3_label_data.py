import pandas as pd # Import pandas for data manipulation
from huggingface_hub import HfApi # Import HfApi to interact with Hugging Face Hub
import gc # Import garbage collector to manage memory when processing large files
import warnings # Import warnings to suppress pandas warnings
warnings.filterwarnings('ignore') # Suppress unnecessary warnings for cleaner output

print("1. Loading filtered subset (28k models)...")
# Load the filtered subset of text-generation models
df = pd.read_parquet("hub-stats/filtered_subset.parquet")

# Convert createdAt string to a timezone-naive datetime object for accurate date arithmetic
df['createdAt'] = pd.to_datetime(df['createdAt'], format='ISO8601', utc=True).dt.tz_localize(None)

# Calculate the exact dates for day-30 and day-90 after the model's creation
df['target_30'] = df['createdAt'] + pd.Timedelta(days=30)
df['target_90'] = df['createdAt'] + pd.Timedelta(days=90)

# Initialize dictionaries to track the closest snapshot match for day-30 and day-90 downloads/likes
best_30 = {m_id: (float('inf'), None, None) for m_id in df['id']}
best_90 = {m_id: (float('inf'), None, None) for m_id in df['id']}

# Create fast lookup dictionaries for target dates
target_30_dict = df.set_index('id')['target_30'].to_dict()
target_90_dict = df.set_index('id')['target_90'].to_dict()
valid_ids = set(df['id']) # Create a set of valid IDs for fast filtering

print("2. Fetching list of snapshot files from Hugging Face...")
api = HfApi() # Initialize the Hugging Face API client
# List all files in the weekly snapshots repository
files = api.list_repo_files("hfmlsoc/hub_weekly_snapshots", repo_type="dataset")

# Filter files to only those between Jan 2025 and Oct 2025 (the relevant timeline for our models)
parquet_files = []
for f in files:
    if f.endswith('.parquet') and 'models/' in f:
        date_str = f.split('/')[1]
        try:
            date_obj = pd.to_datetime(date_str)
            if pd.to_datetime("2025-01-01") <= date_obj <= pd.to_datetime("2025-10-31"):
                parquet_files.append((date_obj, f))
        except ValueError:
            pass

# Sort the snapshot files chronologically
parquet_files.sort(key=lambda x: x[0])

print(f"Found {len(parquet_files)} relevant snapshot files (skipping 2024 and late 2025 files). Processing...\n")

# Stream through each snapshot one by one to prevent memory crashes
for snapshot_date, file_path in parquet_files:
    print(f"Processing snapshot: {snapshot_date.date()}")
    try:
        # Load 'id', 'downloads', and 'likes' columns directly from the remote Hugging Face file
        snap_df = pd.read_parquet(f"hf://datasets/hfmlsoc/hub_weekly_snapshots/{file_path}", columns=['id', 'downloads', 'likes'])
        # Filter down to only the models we care about
        snap_df = snap_df[snap_df['id'].isin(valid_ids)]
        
        # Iterate over the filtered rows to check if this snapshot is the closest to their target dates
        for _, row in snap_df.iterrows():
            m_id = row['id']
            downloads = row['downloads']
            likes = row.get('likes', 0) # Safely get likes, defaulting to 0 if missing
            
            # Check Day 30 proximity
            t30 = target_30_dict[m_id]
            diff_30 = abs((snapshot_date - t30).days)
            if diff_30 < best_30[m_id][0]:
                best_30[m_id] = (diff_30, downloads, likes) # Update if this snapshot is closer
                
            # Check Day 90 proximity
            t90 = target_90_dict[m_id]
            diff_90 = abs((snapshot_date - t90).days)
            if diff_90 < best_90[m_id][0]:
                best_90[m_id] = (diff_90, downloads, likes) # Update if this snapshot is closer
                
        # Delete the snapshot dataframe from memory and run garbage collection
        del snap_df
        gc.collect()
        
    except Exception as e:
        print(f"Failed to process {file_path}: {e}")

print("\n3. Finished processing all snapshots. Joining data back to main dataset...")
# Map the best found download and like values back to our main dataframe
df['downloads_day30'] = df['id'].map(lambda x: best_30[x][1])
df['downloads_day90'] = df['id'].map(lambda x: best_90[x][1])
df['likes_day30'] = df['id'].map(lambda x: best_30[x][2])
df['likes_day90'] = df['id'].map(lambda x: best_90[x][2])

# Drop models that didn't have data for both day-30 and day-90
df_joined = df.dropna(subset=['downloads_day30', 'downloads_day90', 'likes_day30', 'likes_day90'])
print(f"\nJoin Complete! Data retention: {len(df_joined)} / {len(df)} models have both day30 and day90 values.")

print("\n4. Building trajectory labels...")
# Calculate the growth ratio between day 30 and day 90
df_joined['growth_ratio'] = (df_joined['downloads_day90'] - df_joined['downloads_day30']) / (df_joined['downloads_day30'] + 1)

# Categorize the growth into discrete labels
def categorize_growth(ratio):
    if ratio > 0.20:
        return 'growing' # Grew by more than 20%
    elif ratio < -0.20:
        return 'declining' # Declined by more than 20%
    else:
        return 'stable' # Remained stable

# Apply the categorization function to create the target label
df_joined['trajectory_label'] = df_joined['growth_ratio'].apply(categorize_growth)

print("\nFinal Trajectory Label Distribution:")
print(df_joined['trajectory_label'].value_counts(normalize=True))

# Save the final labeled dataset
df_joined.to_parquet("hub-stats/labeled_subset.parquet", index=False)
print("\nSuccess! Saved to 'hub-stats/labeled_subset.parquet'. Process complete.")
