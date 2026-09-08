import pandas as pd
from sklearn.decomposition import PCA
import plotly.express as px

print("Loading data for 3D visualization...")
df = pd.read_parquet("hub-stats/model_features.parquet")

# Drop non-feature columns
drop_cols = ['id', 'createdAt', 'target']
X = df.drop(columns=drop_cols)
y = df['target']

# Map the targets to string labels for the plot legend
target_names = {0: "Declining", 1: "Stable", 2: "Growing"}
df['Trajectory'] = df['target'].map(target_names)

print("Compressing 17 dimensions of data into a 3D space using PCA...")
# Use Principal Component Analysis (PCA) to crush the 17 features down into 3 (X, Y, Z)
pca = PCA(n_components=3)
components = pca.fit_transform(X)

# Create a new DataFrame for plotting
plot_df = pd.DataFrame(data = components, columns = ['X_Axis', 'Y_Axis', 'Z_Axis'])
plot_df['Trajectory'] = df['Trajectory']
plot_df['Model ID'] = df['id']

# Sample down to 3,000 points so the 3D plot doesn't lag the browser
plot_df_sampled = plot_df.sample(n=3000, random_state=42)

print("Rendering 3D Interactive Plot...")
fig = px.scatter_3d(
    plot_df_sampled, 
    x='X_Axis', 
    y='Y_Axis', 
    z='Z_Axis',
    color='Trajectory',
    hover_name='Model ID',
    color_discrete_map={"Declining": "red", "Stable": "gray", "Growing": "green"},
    title="3D Visualization of the AI's Decision Space (PCA)",
    opacity=0.7
)

# Customize the background to look sleek and dark
fig.update_layout(
    scene = dict(
        xaxis = dict(showbackground=False),
        yaxis = dict(showbackground=False),
        zaxis = dict(showbackground=False)
    ),
    paper_bgcolor="black",
    plot_bgcolor="black",
    font=dict(color="white")
)

# Save as an interactive HTML file
output_file = "hub-stats/3d_brain.html"
fig.write_html(output_file)
print(f"\nSuccess! Open {output_file} in your web browser to interact with the 3D map.")
