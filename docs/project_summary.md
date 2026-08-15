# Project Summary: Predicting Model Adoption Trajectory on the Hugging Face Hub

This document outlines the end-to-end process and honest, empirical results for our project aimed at predicting whether a newly uploaded AI model on Hugging Face will grow, decline, or remain stable, using early metadata and day-30 adoption signals.

---

## Phase 1: Data Acquisition and Scoping

### **Step 1: Filtering the Raw Data**
We began with a 1.4GB point-in-time snapshot of the Hugging Face Hub (`models.parquet`), containing almost 3 million models. To create a highly relevant research scope, we filtered this dataset down using exactly these constraints:
- `pipeline_tag = 'text-generation'`
- `createdAt` between January 1, 2025 and June 30, 2025.
- `downloads >= 10`

**Finding on Row Count:** The exact query specified yielded **20,278 models**. (Note: While preliminary estimates expected ~28k models, running the exact constraints on the local `models.parquet` file returns exactly 20,278 rows. This is the locked, ground-truth subset.)

---

## Phase 2: Building the Historical Labels

### **Step 2 & 3: Mining Historical Weekly Snapshots**
To build our growth labels, we needed historical data. We connected to Hugging Face's `hub_weekly_snapshots` archive. 
- To prevent memory exhaustion (RAM crashes), we built a highly optimized streaming script.
- The script downloaded 44 relevant weekly snapshots (Jan–Oct 2025) one by one, searched for our 20,278 models, extracted download numbers at **Day 30** and **Day 90**, and then deleted the snapshot from memory.

### **Step 4: Creating the Trajectory Label**
Using the Day 30 and Day 90 counts, we calculated the growth ratio and bucketed them:
- **Growing:** Growth ratio > +20%
- **Declining:** Growth ratio < -20%
- **Stable:** Everything in between.

**Retention:** **19,578 models** successfully had both day-30 and day-90 values. 
**Label Distribution:** Declining (53.7%), Growing (32.5%), Stable (13.8%).

---

## Phase 3: Feature Engineering

We processed the raw metadata into numerical/categorical features:
1. **Early Adoption Signal:** `log_downloads_day30` (Log-transformed).
2. **Lineage:** `is_finetune` (binary).
3. **Documentation Completeness:** `card_length` and `card_num_keys`.
4. **Repository Size:** `num_repo_files`.
5. **Model Architecture:** `model_size_params` (Parameter count from `safetensors`).
6. **Categorical Encodings:** Top 5 `library_name` and `license` types.

---

## Phase 4: Model Training and Empirical Evaluation

We used a **time-based train/test split** to prevent data leakage:
- **Training Data:** 11,515 models (Jan 1 to April 30).
- **Testing Data:** 8,063 models (May 1 to June 30).

### **The Baseline**
A "dumb" baseline model that completely ignores the data and always predicts the majority class ("declining") achieves an accuracy of **50.8%**. Any machine learning model must beat this to prove it has learned anything.

### **Addressing Class Imbalance**
Our dataset is imbalanced (only 13.8% of models are "stable"). To prevent the model from ignoring the stable class, we applied `class_weight='balanced'` to Logistic Regression and computed sample weights for XGBoost.

### **Result 1: XGBoost (Standard with Day-30 Downloads)**
- **Overall Accuracy:** 58.7%
- **Performance vs Baseline:** This is an ~8-point improvement over the 50.8% dumb baseline. 
- **Recall by Class:** Declining (65%), Growing (55%), Stable (45%). 
- **Conclusion:** By using sample weights, the model successfully learned to identify the minority "stable" class, jumping from a 0% recall to a 45% recall! The model is making meaningful distinctions across all three trajectories.

### **Result 2: XGBoost (Metadata Only — No Day-30 Downloads)**
To answer a core research question—*does metadata alone predict trajectory?*—we ran a model entirely excluding `log_downloads_day30`.
- **Overall Accuracy:** 41.3%
- **Conclusion:** Without the day-30 early signal, the accuracy drops significantly *below* the dumb baseline (50.8%). This is a critical, honest research finding: **Metadata alone (documentation, license, parameters) is not enough to predict long-term trajectory.** Early momentum (day-30 downloads) carries almost the entire predictive weight. 

---

## Phase 5: Explainability (SHAP)

We applied **SHAP** to our standard XGBoost model. The resulting summary plot (`hub-stats/shap_feature_importance.png`) visually confirms our empirical findings: `log_downloads_day30` overwhelmingly dominates the model's decision-making process, while metadata features (like `card_length` and `num_repo_files`) provide only minor supplementary signal.
