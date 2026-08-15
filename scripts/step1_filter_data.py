import duckdb # Import duckdb to run efficient SQL queries on parquet files

# Query the parquet file directly to filter text-generation models created in early 2025 with at least 10 downloads
df = duckdb.sql("""
    SELECT *
    FROM 'hub-stats/models.parquet'
    WHERE pipeline_tag = 'text-generation'
      AND createdAt >= '2025-01-01'
      AND createdAt < '2025-07-01'
      AND downloads >= 10
""").df()

print(f"Shape: {df.shape}") # Print the final number of rows and columns after filtering
df.to_parquet("hub-stats/filtered_subset.parquet", index=False) # Save the filtered dataset for the next step
