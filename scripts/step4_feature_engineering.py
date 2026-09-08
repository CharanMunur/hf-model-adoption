import pandas as pd # Import pandas for data manipulation
import numpy as np # Import numpy for numerical operations like log transform
import json # Import json to parse model card metadata
import ast # Import ast to safely evaluate strings as lists/dicts

print("Loading labeled dataset...")
df = pd.read_parquet("hub-stats/labeled_subset.parquet") # Load the dataset generated in step 3
print(f"Original shape: {df.shape}")

# Create an empty dataframe to hold our final machine learning features
features = pd.DataFrame(index=df.index)
features['id'] = df['id'] # Keep ID for tracking and joining
features['createdAt'] = df['createdAt'] # Keep createdAt to split data by time later

# 1. Early adoption signals
print("Processing early adoption signals (downloads & likes)...")
# We log-transform downloads and likes because they follow a power-law distribution
features['log_downloads_day30'] = np.log1p(df['downloads_day30'])
features['log_likes_day30'] = np.log1p(df['likes_day30'])

# 2. Trending Score
print("Processing trending score...")
features['trending_score'] = df['trendingScore'].fillna(0.0)

# 3. Model Formats (GGUF)
print("Processing GGUF format flag...")
features['is_gguf'] = df['gguf'].notna().astype(int)

# 4. Community/Context tags (arXiv, Merges, Alignment)
print("Processing tag-based features (arXiv, merges, instruct-tuning)...")
def has_arxiv_link(tags):
    if not isinstance(tags, (list, np.ndarray)):
        return 0
    return int(any('arxiv:' in str(t).lower() for t in tags))

def is_model_merge(tags):
    if not isinstance(tags, (list, np.ndarray)):
        return 0
    return int(any('merge' in str(t).lower() for t in tags))

def is_aligned(tags):
    if not isinstance(tags, (list, np.ndarray)):
        return 0
    alignment_keywords = ['instruct', 'chat', 'dpo', 'rlhf', 'sft']
    return int(any(any(kw in str(t).lower() for kw in alignment_keywords) for t in tags))

features['has_arxiv'] = df['tags'].apply(has_arxiv_link)
features['is_merge'] = df['tags'].apply(is_model_merge)
features['is_instruction_tuned'] = df['tags'].apply(is_aligned)

# 5. Author Reputation (Top 20 Authors)
print("Processing author reputation...")
df['author_name'] = df['id'].apply(lambda x: x.split('/')[0] if '/' in str(x) else 'individual')
top_authors = df['author_name'].value_counts().nlargest(20).index.tolist()
features['author'] = df['author_name'].apply(lambda x: x if x in top_authors else 'other')
author_dummies = pd.get_dummies(features['author'], prefix='auth')
features = pd.concat([features, author_dummies], axis=1)
features.drop('author', axis=1, inplace=True)

# 6. Framework/Library
print("Processing library_name...")
# Get the top 5 most common libraries, and group everything else as 'other'
top_libs = df['library_name'].value_counts().nlargest(5).index.tolist()
features['library_name'] = df['library_name'].apply(lambda x: x if x in top_libs else 'other')
# One-hot encode the library names into binary columns (1 or 0)
library_dummies = pd.get_dummies(features['library_name'], prefix='lib')
features = pd.concat([features, library_dummies], axis=1) # Add dummies to feature set
features.drop('library_name', axis=1, inplace=True) # Drop original text column

# 7. Fine-tune lineage (baseModels)
print("Processing baseModels...")
# Binary feature: 1 if the model has a base model (it's a finetune), 0 otherwise
features['is_finetune'] = df['baseModels'].notna().astype(int)

# 8. License Type & Documentation Completeness
print("Processing cardData (License and Documentation Completeness)...")
def extract_card_features(card_data_str):
    if pd.isna(card_data_str): # Handle missing metadata
        return 'unknown', 0, 0
    try:
        data = json.loads(card_data_str) # Parse the JSON metadata
        license = data.get('license', 'unknown') # Extract license type
        if isinstance(license, list): # Handle cases where multiple licenses are provided
            license = license[0] if len(license) > 0 else 'unknown'
        
        # Calculate proxies for documentation completeness
        num_keys = len(data.keys()) # Number of structured metadata fields provided
        card_length = len(card_data_str) # Total character length of the metadata block
        return license, num_keys, card_length
    except Exception:
        return 'unknown', 0, 0 # Fallback for malformed JSON

# Apply the extraction function to build the documentation features
card_features = df['cardData'].apply(extract_card_features)
features['license'] = [x[0] for x in card_features]
features['card_num_keys'] = [x[1] for x in card_features]
features['card_length'] = [x[2] for x in card_features]

# Top 5 licenses, group the rest as 'other', and one-hot encode them
top_licenses = features['license'].value_counts().nlargest(5).index.tolist()
features['license'] = features['license'].apply(lambda x: x if x in top_licenses else 'other')
license_dummies = pd.get_dummies(features['license'], prefix='lic')
features = pd.concat([features, license_dummies], axis=1)
features.drop('license', axis=1, inplace=True) # Drop original text column

# 9. Siblings (Files in repo)
print("Processing siblings (Repo size/files)...")
def extract_siblings_count(siblings_val):
    try:
        if isinstance(siblings_val, str): # Parse if it's a string representation of a list
            siblings = ast.literal_eval(siblings_val)
        else:
            siblings = siblings_val
        if isinstance(siblings, (list, np.ndarray)): # Return the number of files in the repo
            return len(siblings)
        return 0
    except:
        return 0

features['num_repo_files'] = df['siblings'].apply(extract_siblings_count)

# 10. Model size (Parameters)
print("Processing model size (safetensors)...")
def extract_model_size(safetensors_val):
    if pd.isna(safetensors_val): # Handle missing model size data
        return 0.0
    try:
        if isinstance(safetensors_val, str): # Parse if it's a string representation of a dict
            st = ast.literal_eval(safetensors_val)
        else:
            st = safetensors_val
        params = st.get('parameters', {}) # Extract the parameters dictionary
        return sum(params.values()) # Sum the parameter counts across all data types
    except:
        return 0.0

features['model_size_params'] = df['safetensors'].apply(extract_model_size)

# Target Variable mapping (Convert string labels to integer classes for ML)
features['target'] = df['trajectory_label'].map({'declining': 0, 'stable': 1, 'growing': 2})

print("Dropping rows with missing target...")
features.dropna(subset=['target'], inplace=True) # Drop any rows that failed labeling

print("Final feature set shape:", features.shape)
print("Features built:", features.columns.tolist())

# Save the final machine-learning-ready features
features.to_parquet("hub-stats/model_features.parquet", index=False)
print("Saved feature dataset to hub-stats/model_features.parquet")
