import pandas as pd # Import pandas for data manipulation and analysis

sample_file = "models/2024-07-24/models.parquet" # Define the path to a single weekly snapshot file for testing
# Load only the 'id' and 'downloads' columns from the remote Hugging Face dataset to save memory
sample = pd.read_parquet(f"hf://datasets/hfmlsoc/hub_weekly_snapshots/{sample_file}", columns=['id', 'downloads'])

print("Shape:", sample.shape) # Print the number of models in this specific snapshot
print("Columns:", sample.columns.tolist()) # Print the column names to verify we only grabbed id and downloads
print(sample.head(5)) # Display the first 5 rows to inspect the data format
