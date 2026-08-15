# Predicting Model Adoption Trajectory on the Hugging Face Hub

This repository contains the code for an end-to-end machine learning project aimed at predicting whether a newly uploaded AI model on the Hugging Face Hub will grow, decline, or remain stable, using early metadata and day-30 adoption signals.

---

## 📖 Required Reading Before Starting
Before running any code, please navigate to the `docs/` folder and read **`project_summary.md`** and **`project-context.md`**. These documents explain exactly what this project does, why we are doing it, and detail our empirical findings (such as our discovery that metadata alone cannot predict trajectory).

---

## 🛠️ System Requirements
- **Python:** Requires **Python 3.10 or higher** (Tested on 3.12).
- **Disk Space:** You will need roughly **3 GB of free disk space** to hold the raw 1.4GB snapshot and the intermediate `.parquet` files generated during processing.
- **RAM / Memory:** You will need at least **8GB of RAM**. *(Warning: Step 3 streams large amounts of data. Please close memory-heavy applications before running it. If the script crashes with a memory error, verify your background processes and try again).*

---

## Project Structure

- `docs/`: Contains project context, task instructions, and comprehensive summaries of our empirical findings.
- `scripts/`: Sequential Python scripts for data filtering, processing, feature engineering, and modeling.
  - `step1_filter_data.py`: Filters the raw `models.parquet` down to the target scope.
  - `step2_explore_snapshots.py`: *(Exploratory only. Used to map the snapshot structure. You can skip running this!)*
  - `step3_label_data.py`: Memory-efficient streaming script to join the subset against historical snapshots.
  - `step4_feature_engineering.py`: Converts raw metadata into ML-ready numerical and categorical features.
  - `step5_model_training.py`: Trains Logistic Regression and XGBoost models, evaluates against baselines, and generates SHAP explanations.
- `hub-stats/`: Directory for storing local dataset files and output artifacts. (Note: Data files are ignored by git due to size limits).

---

## Setup Instructions (Windows Guide)

Because the raw dataset is 1.4GB, it is not included in this GitHub repository. You will need to download the data and set up your Python environment locally by following these exact steps.

### Step 1: Clone the Repository
Open Command Prompt or PowerShell and clone this repo to your machine:
```cmd
git clone <URL_OF_THIS_REPOSITORY>
cd <REPOSITORY_FOLDER_NAME>
```

### Step 2: Create the Data Folder
You must manually create the folder where the data will live. Inside the project folder, run:
```cmd
mkdir hub-stats
```

### Step 3: Set Up the Python Environment
It is highly recommended to use a virtual environment so you don't mess up your system's Python packages. Run these commands in your terminal (make sure you are in the root project folder):

**1. Create the virtual environment:**
```cmd
python -m venv venv
```

**2. Activate the virtual environment:**
*For Command Prompt (CMD):*
```cmd
venv\Scripts\activate.bat
```
*For PowerShell:*
```powershell
venv\Scripts\Activate.ps1
```
*(If PowerShell gives you an execution policy error, run this first: `Set-ExecutionPolicy Unrestricted -Scope CurrentUser`)*

**3. Install all required dependencies:**
```cmd
pip install pandas numpy scikit-learn xgboost shap matplotlib huggingface_hub duckdb pyarrow
```

### Step 4: Download the Raw Data
You need to download the massive `models.parquet` file from Hugging Face and place it in the folder you just created.

**Option A (Browser Download):**
1. Go to this exact URL: [https://huggingface.co/datasets/cfahlgren1/hub-stats/resolve/main/models.parquet](https://huggingface.co/datasets/cfahlgren1/hub-stats/resolve/main/models.parquet)
2. Move the downloaded `models.parquet` file directly into the `hub-stats/` folder.

**Option B (CLI Fallback):**
If the browser download is slow or fails, ensure your virtual environment is active (so the Hugging Face CLI is available) and run this command from the root project folder:
```cmd
hf download cfahlgren1/hub-stats models.parquet --repo-type dataset --local-dir ./hub-stats
```

---

## Running the Pipeline and Verifying Outputs

Once your setup is complete and `models.parquet` is sitting in your `hub-stats/` folder, run the pipeline in sequential order. 

*(Note: We skip Step 2, as it was strictly for exploration).*

**1. Filter the Raw Data**
```cmd
python scripts/step1_filter_data.py
```
* **Expected Output:** It should run in seconds and create `hub-stats/filtered_subset.parquet`. The terminal should confirm a shape of `(20278, 20)`.

**2. Stream Historical Labels**
```cmd
python scripts/step3_label_data.py
```
* **Warning:** This step is memory and network intensive. Depending on your internet speed, it may take 5–15 minutes.
* **Expected Output:** Creates `hub-stats/labeled_subset.parquet`. The terminal should confirm ~19,578 models were successfully retained with both day-30 and day-90 values.

**3. Build the Machine Learning Features**
```cmd
python scripts/step4_feature_engineering.py
```
* **Expected Output:** Creates `hub-stats/model_features.parquet`. The terminal should confirm a final shape of `(19578, 20)`.

**4. Train and Evaluate the Models**
```cmd
python scripts/step5_model_training.py
```
* **Expected Output:** The script will output accuracy scores, confusion matrices, and baseline comparisons to your terminal. Finally, it will generate and save a visual SHAP chart to `hub-stats/shap_feature_importance.png`.
