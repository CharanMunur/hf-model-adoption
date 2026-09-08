import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.utils.class_weight import compute_sample_weight
from huggingface_hub import HfApi
import json

print("1. Loading historical data and training the AI...")
df = pd.read_parquet("hub-stats/model_features.parquet")

# Prepare training data (using the full dataset for maximum accuracy)
drop_cols = ['id', 'createdAt', 'target']
X = df.drop(columns=drop_cols)
y = df['target']

sample_weights = compute_sample_weight(class_weight='balanced', y=y)

xgb_model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42,
    use_label_encoder=False,
    eval_metric='mlogloss'
)
xgb_model.fit(X, y, sample_weight=sample_weights)
print("AI is trained and ready!\n")

print("-" * 50)
model_id = input("Enter a Hugging Face Model ID (e.g., 'deepseek-ai/DeepSeek-R1'): ").strip()
day30_downloads = int(input("Enter the model's Day 30 download count: ").strip())
day30_likes = int(input("Enter the model's Day 30 like count: ").strip())

print("\nFetching metadata from Hugging Face...")
api = HfApi()

try:
    info = api.model_info(model_id)
    # Extract library
    lib = info.library_name if info.library_name else 'other'
    
    # Extract if finetune (base_model exists in cardData usually, or tags)
    is_finetune = 1 if (info.cardData and 'base_model' in info.cardData) else 0
    
    # Extract siblings (repo size)
    num_repo_files = len(info.siblings) if info.siblings else 0
    
    # Extract card length and keys
    if info.cardData:
        try:
            card_dict = info.cardData.to_dict()
        except AttributeError:
            card_dict = dict(info.cardData)
        card_num_keys = len(card_dict)
        card_length = len(str(card_dict))
        license_type = card_dict.get('license', 'unknown')
        if isinstance(license_type, list):
            license_type = license_type[0] if len(license_type) > 0 else 'unknown'
    else:
        card_num_keys = 0
        card_length = 0
        license_type = 'unknown'

    model_size_params = 0.0
    if info.safetensors and 'parameters' in info.safetensors:
        params = info.safetensors['parameters']
        model_size_params = sum(params.values()) if isinstance(params, dict) else 0.0

    # Extract new features
    trending_score = getattr(info, 'trending_score', 0.0)
    if trending_score is None:
        trending_score = 0.0
    is_gguf = 1 if getattr(info, 'gguf', None) is not None else 0
    
    tags = getattr(info, 'tags', [])
    if not isinstance(tags, list):
        tags = []
    has_arxiv = 1 if any('arxiv:' in str(t).lower() for t in tags) else 0
    is_merge = 1 if any('merge' in str(t).lower() for t in tags) else 0
    alignment_keywords = ['instruct', 'chat', 'dpo', 'rlhf', 'sft']
    is_instruction_tuned = 1 if any(any(kw in str(t).lower() for kw in alignment_keywords) for t in tags) else 0
    
    author_name = model_id.split('/')[0] if '/' in model_id else 'individual'

except Exception as e:
    print(f"Error fetching model data: {e}")
    exit(1)

# Build the feature row exactly matching training data
row_dict = {col: 0.0 for col in X.columns}

# 1. Downloads & Likes
row_dict['log_downloads_day30'] = float(np.log1p(day30_downloads))
row_dict['log_likes_day30'] = float(np.log1p(day30_likes))

# 2. Trending Score
row_dict['trending_score'] = float(trending_score)

# 3. Model Formats
row_dict['is_gguf'] = float(is_gguf)

# 4. Tags
row_dict['has_arxiv'] = float(has_arxiv)
row_dict['is_merge'] = float(is_merge)
row_dict['is_instruction_tuned'] = float(is_instruction_tuned)

# 5. Author
auth_col = f"auth_{author_name}"
if auth_col in row_dict:
    row_dict[auth_col] = 1.0
else:
    row_dict['auth_other'] = 1.0

# 6. Library (One-hot)
lib_col = f"lib_{lib}"
if lib_col in row_dict:
    row_dict[lib_col] = 1.0
else:
    row_dict['lib_other'] = 1.0

# 7. Finetune
row_dict['is_finetune'] = float(is_finetune)

# 8. Card info
row_dict['card_num_keys'] = float(card_num_keys)
row_dict['card_length'] = float(card_length)

# 9. License (One-hot)
lic_col = f"lic_{license_type}"
if lic_col in row_dict:
    row_dict[lic_col] = 1.0
else:
    row_dict['lic_other'] = 1.0

# 10. Repo size & Params
row_dict['num_repo_files'] = float(num_repo_files)
row_dict['model_size_params'] = float(model_size_params)

feature_row = pd.DataFrame([row_dict])

print("\nFeatures Extracted:")
print(feature_row.T)

print("\nAnalyzing trajectory...")
pred = xgb_model.predict(feature_row)[0]
mapping = {0: "DECLINING 📉", 1: "STABLE ➖", 2: "GROWING 📈"}

print("=" * 50)
print(f"Prediction for {model_id}: {mapping[pred]}")
print("=" * 50)
