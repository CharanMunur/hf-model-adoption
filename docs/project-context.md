# Project Context: Predicting Model Adoption Trajectory on the Hugging Face Hub

## 1. Project Title

**Predicting Model Adoption Trajectory on the Hugging Face Hub Using Early Metadata Signals**

## 2. One-Line Summary

Using early-stage metadata and initial adoption signals from newly-uploaded AI models on Hugging Face, we predict whether a model's popularity will grow, stay stable, or decline over subsequent weeks/months — and identify which factors actually drive adoption.

## 3. Background and Motivation

Hugging Face Hub is the largest public platform for sharing AI/ML models, hosting nearly 3 million models. When a new model is uploaded, only a small fraction go on to be widely adopted (high downloads, community traction); the vast majority receive little to no attention. There is currently no reliable early-warning system that tells developers, researchers, or the model authors themselves which newly-uploaded models are likely to matter.

This project builds a machine learning system that looks at a model's early, publicly-available signals — its metadata (license, task type, documentation completeness, whether it is a fine-tune of a popular base model) and its first ~30 days of downloads/likes — and predicts its future adoption trajectory.

## 4. Assignment Constraints (why this project was scoped this way)

- Must publish a paper based on this project as part of a BTech final-year requirement.
- Must use **real data**, explicitly **not synthetic or augmented data from Kaggle**. Government data or other authentic real-world sources were suggested.
- Project must include machine learning; AI (e.g., LLMs) is optional, not required.
- The research does not need to be entirely novel/previously unclaimed — it needs to be **meaningfully different** from existing published work (different data slice, scope, features, or methodology), not a bare replication of prior work.
- Team members are not AI/ML specialists — the project needed to be feasible for a team without deep AI/ML background (ruling out approaches like RAG systems or AI agents, which require LLM/embedding/vector-database expertise the team does not have, and which tend to be engineering/application demos rather than empirical, real-data-driven research).

## 5. Why Hugging Face Hub Data Was Chosen

- Real, non-synthetic, directly verifiable data pulled from Hugging Face's own public API/dataset — satisfies the "real data" requirement without ambiguity.
- Active, legitimate, and current research area with real academic precedent (see Related Work section below) — reviewers will not dismiss the topic as non-research.
- Uses tabular/structured data (not images, audio, or raw unstructured text at scale), making it approachable with standard, well-documented ML techniques (Logistic Regression, Random Forest, XGBoost) rather than requiring deep learning expertise.
- Plays to the team's existing skills: working with APIs, structured data pipelines, and general software development — not requiring new domain expertise (e.g., hydrology, law, telecom).
- Hugging Face is named explicitly and specifically throughout — not vaguely referred to as "open-source models," since the Hub hosts a mix of licensing types (fully open-source, open-weight-but-restricted, and gated models), so "open-source" would be an inaccurate description. Naming the actual data source is also a reproducibility requirement for any legitimate empirical paper.

## 6. Data Source Details

**Primary dataset:** `cfahlgren1/hub-stats` on Hugging Face
(https://huggingface.co/datasets/cfahlgren1/hub-stats)

This is a snapshot dataset of the entire Hugging Face Hub, containing multiple tables (subsets): `models`, `datasets`, `spaces`, `arxiv_papers`, etc. This project uses only the `models.parquet` table.

**Total size of `models.parquet`:** 2,984,779 rows, 20 columns, ~1.4GB on disk.

**Columns available:**
- `_id` — internal database ID
- `id` — actual model name/namespace (e.g., `meta-llama/Llama-3.2-11B`)
- `author` — uploader/organization name
- `cardData` — structured model-card metadata (license, datasets used, evaluation metrics) — key source for documentation-completeness features
- `inferenceProviderMapping` — which inference providers serve the model (infrastructure detail, likely not used as a feature)
- `lastModified` — last update timestamp
- `likes` — like count
- `trendingScore` — Hub's internal trending metric
- `config` — architecture configuration details
- `downloads` — current download count (point-in-time snapshot only)
- `downloadsAllTime` — cumulative all-time download count
- `safetensors` — file format/size info
- `tags` — free-form list containing license, language, linked datasets, arXiv references, etc. (requires parsing)
- `pipeline_tag` — task category (text-generation, image-classification, etc.) — primary filter column
- `library_name` — framework used (transformers, diffusers, etc.)
- `transformersInfo` — framework-specific technical details
- `siblings` — list of actual files in the repo (could inform a "documentation present" feature)
- `createdAt` — upload/creation date
- `baseModels` — fine-tune lineage (which base model this model was derived from, if any) — key feature for adoption prediction
- `gguf` — quantization/architecture details (sparse, mostly NaN for most rows)

**Secondary datasets (for building growth labels — time-series history):**
- `hfmlsoc/hub_weekly_snapshots` — weekly historical snapshots of the Hub, needed to compute how a model's downloads changed over time (not available from a single point-in-time snapshot alone).
- `librarian-bots/model_cards_with_metadata` — richer, structured model-card content, useful for documentation-completeness features if `cardData` alone proves insufficient.

## 7. Data Exploration Findings (real numbers, verified via DuckDB queries on the actual file)

- Total rows in `models.parquet`: **2,984,779**
- Date range of `createdAt`: **March 2, 2022 to August 12, 2026**
- `pipeline_tag` value counts (top categories):
  - NaN (no tag assigned): 1,969,179 — excluded from analysis, as these lack the task-category information needed
  - text-generation: 398,267
  - text-classification: 120,801
  - text-to-image: 108,584
  - reinforcement-learning: 74,955
  - automatic-speech-recognition: 34,945
  - (remaining categories are smaller; full list available on request)
- `text-generation` models by creation year: 2022: 8,797 | 2023: 32,268 | 2024: 114,477 | 2025: 139,103 | 2026 (partial year): 103,622

## 8. Final Scoped Dataset (the actual working dataset for this project)

**Filter applied:**
- `pipeline_tag = 'text-generation'`
- `createdAt` between January 1, 2025 and June 30, 2025 (a 6-month window)
- `downloads >= 10` (excludes one-off/test uploads with no meaningful adoption signal)

**Resulting size: 28,276 rows** — the actual dataset this project will train and evaluate on.

**Rationale for this scope:**
- `text-generation` was chosen as the largest legitimate task category with real, current relevance (the LLM ecosystem is the most active part of the current AI landscape).
- The Jan–Jun 2025 window ensures every model has enough elapsed time (well over a year, as of the project's working date) for a genuine adoption trajectory to have played out, avoiding the edge-of-data problem of models created too recently to evaluate.
- The `downloads >= 10` threshold is a methodologically justified filter, not arbitrary trimming: it removes negligible/one-off uploads with no real-world adoption signal to learn from, consistent with prior published findings on this platform (see Related Work) that a large majority of models receive effectively zero attention.
- 28,276 rows is a practical, trainable size: small enough to work with on modest hardware (8GB RAM laptop), large enough to be statistically meaningful for a classification task.

## 9. Research Question

Can early-stage metadata and initial adoption signals (approximately the first 30 days after a model's upload) predict a model's longer-term download/adoption trajectory (growing, stable, or declining) on the Hugging Face Hub?

## 10. Planned Features (inputs to the model)

- License type (parsed from `tags` or `cardData`)
- Task category (`pipeline_tag`) — held constant in this scoped version (text-generation only), but could be a comparative feature in an extended version
- Documentation/model-card completeness score (derived from `cardData` and/or `siblings`)
- Fine-tune lineage: whether the model is derived from a known/popular base model (`baseModels`)
- Framework/library used (`library_name`)
- Early adoption signals: downloads and likes at approximately day 30 after `createdAt` (requires the weekly snapshot dataset)
- Model size/architecture info where available (`safetensors`, `config`)

## 11. Planned Label (output the model predicts)

A trajectory classification for each model: **growing**, **stable**, or **declining**, computed by comparing download counts at an early point (e.g., day 30) against a later point (e.g., day 90+) using the weekly historical snapshot dataset. An alternative framing under consideration is a regression target (predicted download count at day 90 using day-30 features) instead of three-class classification.

## 12. Planned Machine Learning Approach

- **Type:** Supervised learning, classification (or optionally regression).
- **Baseline model:** Logistic Regression — simple, interpretable sanity-check.
- **Main models:** Random Forest and XGBoost (gradient boosting) — standard, well-established choices for structured/tabular data with mixed categorical and numerical features. Chosen specifically over deep learning approaches because the data is tabular metadata, not images/audio/raw text at scale; tree-based models are the established, better-performing standard for this data type, consistent with prior published research on analogous platforms (GitHub, npm — see Related Work).
- **Explainability:** SHAP (SHapley Additive exPlanations) applied to the trained model to identify which features most strongly drive predictions — this interpretive layer is intended as the project's core research contribution, not just predictive accuracy.
- **Evaluation:** Train/test split done by time (models created before a cutoff date used for training, models after used for testing) rather than random split, to avoid data leakage from future information. Metrics: accuracy, F1-score (classification) or RMSE/MAE (if regression framing is used).

## 13. Python Libraries and Tools

- Data access: `huggingface_hub`, `duckdb`
- Data handling: `pandas`, `pyarrow`, `numpy`
- Feature engineering and modeling: `scikit-learn`, `xgboost` (or `lightgbm` as a lighter alternative)
- Explainability: `shap`
- Visualization: `matplotlib`, `seaborn`
- Environment: `jupyter` notebooks, Python virtual environment (`venv`)

## 14. Related Work (found via structured literature search using Elicit)

1. **"Forecasting Open-Weight AI Model Growth on Hugging Face"** (Bhandari, Chen, Gao — 2025, arXiv:2502.15987). The closest existing paper to this project's research question — also forecasts trajectory/growth of models on Hugging Face Hub. However, their method is a citation-dynamics-inspired parametric model (borrowed from how scientific citation counts are modeled, using parameters for immediacy, longevity, and relative fitness) applied to fine-tune lineage growth. This project's approach differs methodologically: a feature-based supervised ML classification/regression approach using model metadata (documentation, license, early downloads), rather than parametric curve-fitting. This distinction is the primary basis for this project's differentiation from existing work.

2. **"Model Hubs and Beyond: Analyzing Model Popularity, Performance, and Documentation"** (Kadasi et al., 2025, arXiv:2503.15222). Found that model popularity does not necessarily correlate with actual model performance, and that documentation is frequently incomplete or overstated (roughly 80% of studied models lacked detailed information; about 88% overstated performance in their model cards). This supports the choice to include documentation completeness as a feature, and provides a citable justification and a caution: this project predicts adoption, not quality — the two are shown to be distinct in prior work.

3. **"What's documented in AI? Systematic Analysis of 32K AI Model Cards"** (Liang et al., 2024, arXiv:2402.05160). Large-scale analysis of model card completeness across the Hub; found that adding detailed model cards to previously sparse ones was moderately correlated with increased weekly download rates. Direct precedent supporting documentation completeness as a predictive feature.

4. **"The AI community building the future? A quantitative analysis of development activity on Hugging Face Hub"** (Osborne, Ding, Kirk — 2024, peer-reviewed journal article, Springer, DOI 10.1007/s42001-024-00300-8). Found that activity on the Hub is highly concentrated: over 70% of models have zero downloads, and roughly 1% of models account for 99% of all downloads. This finding directly informed the decision to filter out near-zero-download models in this project's dataset scoping, and confirms this research area has cleared a real peer-reviewed academic bar, not just preprint-level interest.

5. Additional supporting precedent from analogous (non-Hugging-Face) platforms was also reviewed, confirming that feature-based trajectory/growth prediction is an established and accepted methodology elsewhere, not experimental: "Predicting the Popularity of GitHub Repositories" (2016), "Predicting Popularity of Open Source Projects Using Recurrent Neural Networks" (2019, predicts star growth over 1/7/14/30 days), "Ensemble Learning to Predict Npm Package Downloads" (2022), "Understanding Popularity Growth of Packages in JavaScript Package Ecosystem" (2018).

## 15. How This Project Differs From Existing Work (key differentiation, to be stated explicitly in the paper's related-work section)

- Unlike the closest existing HF-specific trajectory paper (item 1 above), which uses citation-dynamics-style parametric modeling, this project uses a feature-based supervised ML approach grounded in explicit, interpretable metadata features.
- Most other existing HF Hub research (items 2–4) is descriptive/correlational (documentation vs. downloads, popularity vs. performance) rather than predictive — this project builds an actual forward-looking predictive model, not just a correlational analysis.
- This project explicitly incorporates an explainability layer (SHAP) to answer not just "did it grow" but "what specifically predicted that outcome" — directly actionable for both model authors and users.

## 16. Advantages of This Project

- Uses real, verifiable, non-synthetic data.
- Addresses a genuine, currently unsolved practical problem (no existing early-warning system for model adoption exists on the platform).
- Produces an explainable, not just predictive, output.
- Feasible to build and defend on modest hardware, using established, well-documented, non-specialist ML techniques.
- Builds on credible precedent from both Hugging-Face-specific and analogous-platform research.

## 17. Limitations (to be stated honestly in the paper)

- Downloads/likes are an imperfect proxy for genuine adoption or model quality — a model can be re-downloaded repeatedly by automated systems (e.g., CI/CD pipelines) without reflecting real human interest. Prior work (item 2 above) confirms popularity and performance are not the same thing.
- Findings will be correlational, not causal — the project can identify which features are associated with growth, not prove they cause it.
- Label construction depends on the completeness and coverage of the weekly historical snapshot dataset; gaps in that data could affect the reliability of the trajectory labels for some models.
- The dataset is heavily imbalanced by nature (most models on the platform receive minimal attention), which needed to be addressed explicitly through the filtering strategy described above (Section 8) rather than ignored.

## 18. Who Benefits / Practical Applications of Findings

- **Model authors:** actionable guidance on what to prioritize before/at launch (e.g., documentation completeness, license choice, base-model selection) based on which features the model identifies as most predictive.
- **Developers/researchers selecting models:** a way to use identified signals as an informed filter when evaluating unfamiliar models, rather than manually reviewing thousands of undocumented options.
- **Platform-level insight:** findings could inform how platforms like Hugging Face design onboarding/upload flows (e.g., prompting for more complete documentation) if certain factors are shown to matter strongly.

## 19. Current Status / Next Steps

- Dataset downloaded, explored, and filtered to the final working scope (28,276 rows) — complete.
- Literature review conducted via Elicit; key related papers identified and reviewed — complete.
- Next: build the growth/adoption trajectory label by joining the filtered dataset against the weekly snapshot dataset (`hfmlsoc/hub_weekly_snapshots`) using model `id` as the join key.
- Then: feature engineering (parsing `tags`/`cardData`/`baseModels`, encoding categorical variables, computing documentation-completeness scores).
- Then: train/test split by time, train baseline and comparison models, evaluate, run SHAP analysis.
- Then: write up findings, with explicit comparison against the related work identified above.