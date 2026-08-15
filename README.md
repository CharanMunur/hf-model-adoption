# Predicting Model Adoption Trajectory on the Hugging Face Hub

This repository contains the code for an end-to-end machine learning project aimed at predicting whether a newly uploaded AI model on the Hugging Face Hub will grow, decline, or remain stable, using early metadata and day-30 adoption signals.

## Project Structure

- `docs/`: Contains project context, task instructions, and comprehensive summaries of our empirical findings.
- `scripts/`: Sequential Python scripts for data filtering, processing, feature engineering, and modeling.
  - `step1_filter_data.py`: Filters the raw `models.parquet` down to the target scope.
  - `step2_explore_snapshots.py`: Exploratory script for understanding the Hugging Face weekly snapshot dataset.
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

### Step 3: Download the Raw Data
You need to download the massive `models.parquet` file from Hugging Face and place it in the folder you just created.
1. Open your web browser and go to this exact URL: 
   [https://huggingface.co/datasets/cfahlgren1/hub-stats/resolve/main/models.parquet](https://huggingface.co/datasets/cfahlgren1/hub-stats/resolve/main/models.parquet)
2. The 1.4GB download will start automatically. 
3. Once downloaded, **move the `models.parquet` file directly into the `hub-stats/` folder** inside your project directory.

### Step 4: Set Up the Python Environment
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
pip install pandas numpy scikit-learn xgboost shap matplotlib huggingface_hub duckdb
```

---

## Running the Pipeline

Once your setup is complete and `models.parquet` is sitting in your `hub-stats/` folder, you can run the pipeline from start to finish. 

Make sure your virtual environment is activated, then run the scripts in sequential order from the root directory:

```cmd
python scripts/step1_filter_data.py
python scripts/step3_label_data.py
python scripts/step4_feature_engineering.py
python scripts/step5_model_training.py
```

*(Note: `step3_label_data.py` streams historical data from the internet. Depending on your internet speed, this step will take about 5 to 15 minutes to complete).*
