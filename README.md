# Threat Assessment Operations (TAO) 
## Hung Nguyen, Supra Coder DDI (Data & Development Immersive) Cohort 13 Capstone

**Project status: complete (v2).**

## Table of Contents
- [Overview](#overview)
  - [Project Proposal](#project-proposal)
  - [Pre-Data Cleaning](#pre-data-cleaning)
- [Reproducibility & Setup](#reproducibility--setup)
  - [Crediting Dataset](#crediting-dataset)
  - [Quick Start](#quick-start)
- [Exploratory Data Analysis](#exploratory-data-analysis)
  - [Data Cleaning](#data-cleaning)
  - [Data Visualization](#data-visualization)
- [Models Selected](#models-selected)
  - [Results](#results)
  - [Confusion Matrix](#confusion-matrix)
- [Data Pipeline](#data-pipeline)
  - [Preprocessor](#preprocessor)
  - [Model Fitting](#model-fitting)
  - [Joblib](#joblib)
- [Streamlit](#streamlit)
- [v2 Results](#v2-results)
- [Limitations](#limitations)
- [Lessons Learned](#lessons-learned)
- [Future Directions](#future-directions)
- [If I Continued](#if-i-continued)
- [License](#license)

## Overview

### Project Proposal

Threat Assessment Operations (**TAO**) is a capstone project that documents **exploratory data analysis and implements machine learning classification models** to analyze historical terrorist incident data to support training-oriented Terrorist Risk Assessment via interactive user analysis.   

**Research Question**

How can we model insights from historical terrorist incidents to enhance training effectiveness and risk awareness in Terrorist Risk Assessment?
    
**Minimum Viable Product (MVP)**

The Terrorist Risk Assessor (**TRA**) consists of trained machine learning classification models used through an interactive Streamlit application that runs locally. Streamlit gives it a simple and accessible user interface. Users can interact with historical or hypothetical incident parameters and see how changes affect predicted attack outcomes. The MVP is intended as a complementary analytical tool, supporting Terrorist Risk Assessment by enhancing risk awareness and analytical reasoning rather than replacing human judgment.


### Pre-Data Cleaning 

The dataset contains **181,691 incidents × 135 attributes**. I wrote two functions to address the `Dataset.info()` issue of omitted column outputs due to the large number of columns in the dataset.  

- **`info_dtypes()`** – identifies each column’s data type and summarizes the distribution of numerical and categorical columns to address the omitted columns output.  
- **`summarize_columns()`** – prints, lists, and categorizes all columns into numerical/categorical based on their data types.  

> Output (to see the full output, refer to `info_dtypes()` and `summarize_columns()` functions in `notebooks/eda.ipynb`):

| Category          | Type        | Count |
|------------------|------------|-------|
| **Data Types**    | object     | 58    |
|                   | float64    | 55    |
|                   | int64      | 22    |
| **Columns**       | Numerical  | 77    |
|                   | Categorical| 58    |
| **Total Columns** | —          | 135   |


**Numerical Columns (Float64 + Int64):** 
    
**Examples:** `eventid, iyear, imonth, iday, extended, country, region, latitude, longitude, specificity`


**Categorical Columns (Objects):**

**Examples:** `approxdate, resolution, country_txt, region_txt, provstate, city, location, summary, alternative_txt, attacktype1_txt`


**NaN/Missing Values:**  

106 columns contain **NaN or missing values**. A majority of those columns are sub-categories, which are optional to fill out. This explains why the output shows a wide variation in NaN/missing values across the columns, ranging from nearly all entries missing to only a few.  

    Example
    gsubname3           181671
    weapsubtype4_txt    181621
                        ...  
    specificity              6
    multiple                 1

--- 

## Reproducibility & Setup

### Crediting Dataset

The original Global Terrorism Database (GTD) contains over 180,000 records with 135 columns, and the CSV exceeds GitHub’s file size limits. 
START also [licenses the GTD for non-commercial research and does not allow the raw data to be posted publicly](https://www.start.umd.edu/gtd-terms). For both reasons, the dataset is not included in this repository.

> **Dataset:** Global Terrorism Database (**GTD**)  
**Authors/Maintainers:** Study of Terrorism and Responses to Terrorism (**START**), University of Maryland  
**Data Collected:** Historical terrorist incidents worldwide, including attack types, targets, perpetrators, and outcomes

**Citation:** START (National Consortium for the Study of Terrorism and Responses to Terrorism). (2022). Global Terrorism Database, 1970 - 2020 [data file]. https://www.start.umd.edu/data-tools/GTD

Copyright University of Maryland 2022. This project uses an earlier release from Kaggle that covers 1970 to 2017.

**Additional Resources:**
- [GTD Codebook](https://www.start.umd.edu/sites/default/files/2024-10/Codebook.pdf)
- [UMD START – GTD Portal](https://www.start.umd.edu/gtd/)

### Quick Start

Tested on Windows 11 with Python 3.10. macOS and Linux are untested.

**1. Clone the repository**

```bash
git clone https://github.com/hhnguyen72/terrorism.git
cd terrorism
```

**2. Create the data and model folders**

```bash
mkdir data
mkdir model
```

**3. Download the dataset**

Download the GTD CSV from [Kaggle](https://www.kaggle.com/datasets/START-UMD/gtd) (needs a free Kaggle login) and save it as `data/globalterrorismdb_0718dist.csv`.

**4. Create the environment (conda or pip)**

Conda:

```bash
conda env create -f environment.yml
conda activate tao
```

Or pip, inside a Python 3.10 virtual environment:

```bash
pip install -r requirements.txt
```

Use this same environment for the notebook and the app. Models saved with scikit-learn 1.6.1 do not load in 1.7.2.

**5. Select the kernel**

Open `notebooks/eda.ipynb` in VS Code or Jupyter and select the Python environment from step 4 as the kernel.

**6. Train the models**

Run `notebooks/eda.ipynb` from the top. Skip the code cells in **Note: Grid Search** unless you want Nova, then continue from **Confusion Matrix**.

- This creates Scout and Vanguard in `model/`. Each trained in under 15 seconds on the test PC.
- Nova needs the grid search, which takes 30 to 73 minutes according to the notes in the notebook. It uses all CPU cores.
- A `DtypeWarning` about mixed types is expected.
- Running and saving the notebook changes it and the image files in `img/`. To put the originals back, run `git restore img notebooks` from the repository folder.
- `notebooks/mvp_test.ipynb` is a test notebook. It does not create models, and it needs Nova's model file.

**7. Train the v2 model (optional)**

```bash
python src/train.py --model hgb --tune
```

This takes seconds and creates HGB, the fourth model in the app.

**8. Run the app**

```bash
cd src
streamlit run app.py --server.address localhost
```

The app runs Scout, Vanguard, Nova and HGB side by side. If a model file is missing, that model tells you how to create it. **Randomize inputs** fills in a scenario.

> **Security:** keep `--server.address localhost`. Without it, Streamlit listens on your whole local network.


## Exploratory Data Analysis

### Data Cleaning 

The authors/maintainers have already cleaned and formatted the dataset; so, I worked with the pre-processed dataset. Key steps performed on the dataset:

- Checked for Duplicates: None found
- Selected 7 features and 1 target
- Renamed 6 columns for clarity
- Created 1 derived column ['ismilitary'] based on targttype1_txt  

| Column | Type | Meaning |
|---|---|---|
| Year | number | Year of the incident (1970 to 2017) |
| Month | number | Month of the incident (0 = unknown) |
| Region | text | One of 12 world regions |
| Attack_Type | text | One of 9 attack types |
| Weapon_Type | text | One of 12 weapon types |
| ismilitary | 0 or 1 | 1 if the target was military |
| Nationality | text | Nationality of the target (some missing) |
| success | 0 or 1 | Target column: 1 = successful, 0 = failed |

### Data Visualization

**Note:** The graphs in this section are **statistical representation**.

This line graph shows recorded incidents against **military targets** per year, not all incidents.

![Timeline](img/timeline.png)


This bar graph compares military and non-military incidents by region.

![Region](img/terrorist_incidents_by_region.png)


## Models Selected

I used classification models to predict an outcome (success or failure) with a confidence score. Success follows the GTD's own coding. Failed attacks were attempted but not recorded as successful. I also tried regression, but it was the wrong tool for a yes/no target.

**Classification models used for the MVP:**

>- **Logistic Regression** (`sklearn.linear_model.LogisticRegression`)  
>- **Random Forest** (`sklearn.ensemble.RandomForestClassifier`)  
>- **Random Forest with Hyperparameter Tuning** (`sklearn.ensemble.RandomForestClassifier`)  


**Features (X) & target (y) Selection:** 

    X = df[['Year', 'Month', 'Region', 'Attack_Type','Weapon_Type', 'ismilitary', 'Nationality']]
    y = df['success']

The heatmap below shows correlations between the selected features and the target, helping to visualize which features may have stronger relationships with attack success before training any classification models.

![Heatmap](img/heatmap_features.png)

### Results

The test set has 36,339 incidents: 4,012 failed and 32,327 successful (80/20 stratified split, `random_state=42`). Always predicting "success" scores **88.96%**.

| Model | Accuracy | Failed attacks caught | Failed: precision / recall / F1 | Successful: precision / recall / F1 |
|---|---|---|---|---|
| Scout (logistic regression) | 89.29% | 263 of 4,012 | 0.649 / 0.066 / 0.119 | 0.896 / 0.996 / 0.943 |
| Vanguard (random forest) | 89.12% | 996 of 4,012 | 0.516 / 0.248 / 0.335 | 0.912 / 0.971 / 0.941 |
| Nova (tuned random forest)* | 89% | recall 0.26 of 4,012 | 0.51 / 0.26 / 0.34 | 0.91 / 0.97 / 0.94 |

\* Nova's numbers are from the saved run's classification report in `notebooks/eda.ipynb`, which is rounded to two decimals.

**All three models beat the baseline by less than half a percentage point.** The hard, valuable problem is the minority class: failed attacks. Nova's grid search optimized precision on the majority class (success), but recall on failed attacks is the metric that matters.

Vanguard uses `random_state=42`, so its numbers repeat with the pinned packages.

### Confusion Matrix

The confusion matrices below show how well the corresponding classification model predicted between successful and prevented terrorist incidents.

Rows are actual outcomes and columns are predictions. "Positive" means success.

- **Top-left (true negative):** failed attack, predicted failed
- **Top-right (false positive):** failed attack, predicted successful
- **Bottom-left (false negative):** successful attack, predicted failed
- **Bottom-right (true positive):** successful attack, predicted successful

The second image is the untuned random forest (Vanguard).

![cm_lr](img/cm_lr.png)
![cm_rfc](img/cm_rf.png)


## Data Pipeline

### Preprocessor

First, I wrote a pipeline_preprocessor() function to produce a re-usable output for multiple classification models. Steps performed:

- Load and clean the dataset
- Select features and target
- Split the data into 80% train and 20% test sets
- Handle numeric and categorical features (imputation, scaling, one-hot encoding)

### Model Fitting

Afterwards, I implemented the fit_log_reg() and fit_rfc_model() functions (located in notebooks/eda.ipynb) to fit the output of pipeline_preprocessor() to do the following steps:

>- Fit the classification model (Logistic Regression or Random Forest)
>- Test the features against the target
>- Print the model’s accuracy score
>- Extract feature importances or model coefficients for interpretation

I also performed hyperparameter tuning for the Random Forest model (bm), covering the number of trees, maximum depth, features per split and minimum samples to split, scored on precision of the majority class. It did not improve accuracy over the untuned forest.


### Joblib

Trained model files are not included in this repository. See [Quick Start](#quick-start) to generate them.

After fitting and evaluating my three models (log_reg, rfc, and bm), I preserved the trained models and their corresponding metadata using joblib so the app can load them.

>- Model Name and Trained Date
>- Training Data Description
>- Accuracy
>- Author Information

The notebook saves the training date and the test accuracy of that run. The files in `model/` may come from different runs.


## Streamlit

Important: Before launching the Streamlit app, ensure you have:
- The GTD dataset CSV in the data/ folder
- The trained model files in the model/ folder. Models come from `notebooks/eda.ipynb`; see [Quick Start](#quick-start)

---

Streamlit provides a quick alternative to traditional front-end web development for showcasing interactive applications. Launch the Streamlit application from the `src` folder:

```bash
cd src
streamlit run app.py --server.address localhost
```

The TRA landing page organizes seven features/columns into three user-interactive input sections: **Temporal Context**, **Operational Characteristics**, and **Target Profile**. After the user provides input across all three sections, TRA uses four preserved models — **Scout**, **Vanguard**, **Nova**, and **HGB** (see [v2 Results](#v2-results)) — returning a predicted outcome (success or failure) with a confidence score.

![Homepage](img/tra_homepage.png)

Coefficients/Feature importance for each model is accessible in the Streamlit app after the user inputs. Users can interactively explore how each feature influences the predictions for the three machine learning classification models. 

![Model_Coeff](img/tra_coeff.png)

| Model (Type)                 | Five largest positive coefficients / top 5 importances |
|-------------------------------|-------------------------------------|
| Scout (Logistic Regression)   | Attack_Type_Hostage Taking (Barricade Incident), Nationality_Syria, Nationality_Thailand, Nationality_Myanmar, Nationality_Corsica |
| Vanguard (Random Forest)      | Year, Month, Attack_Type_Assassination, Weapon_Type_Explosives, ismilitary |
| Nova (Random Forest w/ Tuning)| Month, Year, Weapon_Type_Explosives, Attack_Type_Assassination, ismilitary |


Scout's largest coefficient overall is Year (−2.35).

Random forest impurity importance favors numeric features like Month and Year, which have near-zero correlation with success (0.00 and −0.08 in the heatmap).

## v2 Results

The results above are the original capstone. v2 asks one question: can a model find more **failed** attacks, the minority class? Rules were fixed before each run, and every experiment is in [reports/experiments.md](reports/experiments.md).

1. **First test: no meaningful improvement.** The rule needed at least 0.03 more failed-attack recall than Vanguard, with precision of at least 0.50. The best candidate, histogram gradient boosting (HGB), gained 0.005 on validation rows.
2. **Follow-up test: HGB passed.** The first rule compared models held to a precision floor with a Vanguard that had none. A second rule compared both at the same precision, once, on the test rows:

| Model (tuned threshold) | Accuracy | Failed attacks caught | Failed: precision / recall / F1 |
|---|---|---|---|
| Vanguard | 89.28% | 817 of 4,012 | 0.539 / 0.204 / 0.296 |
| HGB | 89.39% | 1,108 of 4,012 | 0.538 / 0.276 / 0.365 |

The majority baseline is still 88.96%. The gain in recall is 0.073 (95% interval 0.060 to 0.086). HGB still misses 2,904 of 4,012 failed attacks, and against the published Vanguard (996 caught) the gain is 0.028, under the bar. The first rule said to ship no new model in that case. I added HGB to the app after the follow-up, to show the trade-off beside the original models. [MODEL_CARD.md](MODEL_CARD.md) covers its limits.

### Run the v2 scripts

```bash
python src/train.py --model vanguard --lock
python src/train.py --model hgb --tune
python src/evaluate.py --model hgb
python src/experiments.py
```

### Run the tests

The tests use fake data, so they run without the GTD:

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Limitations

- The data ends in 2017.
- Reporting bias may lead to underreported incidents.
- The 7 features carry little signal: no model beats the test baseline accuracy by half a percentage point.
- The confidence score is the model's own score. It has not been calibrated.
- This is a training and learning tool, not for operational decisions.
- START's terms allow non-commercial research but do not allow the raw data to be posted publicly, so the data is not included.


## Lessons Learned

Feedback highlighted that my early implementation relied heavily on hard-coding, which limited scalability and maintainability. I planned to convert src/ into a Python package, centralize configuration in a constants.py module, and split library.py, but those changes were planned, not done. I kept the current structure because it reflects my learning journey.

Building TRA with Streamlit taught me the importance of writing clean, maintainable scripts. Early in the project, I relied on a **single library.py** file imported across notebooks and scripts, which made dependencies hard to track and files difficult to manage. To improve workflow clarity, I separated Streamlit-specific functions into **streamlit_script.py** while keeping core app logic in **app.py** (originally streamlit.py). This reduced file length, clarified dependencies, and made the app easier to maintain.

From this capstone, I learned how to build end-to-end ML workflows—from data cleaning and modeling to a local app and stakeholder briefing—using a large, real-world dataset. Experimenting with inferential and classification models to evaluate precision, accuracy, recall, and F1 score helped me understand trade-offs and select the most appropriate approach. After the capstone, I’ve been improving my skills through **Google Cloud Skills Boost learning paths** focused on GenAI application development with Gemini, BigQuery ML + Gemini inference, and end-to-end GenAI app deployment on Google Cloud.

## Future Directions

While the current MVP iteration provides a **local demonstration** of an interactive risk assessment with fixed dataset, it only calculates a **single scenario** at a time. **MVP+** could incorporate **fixed input(s) with variation(s)** to evaluate how the model's confidence and accuracy change across different input variations. Further development could include generating a **printable, reportable output** and data visualization(s) with a standardized template, allowing users to document and share the assessment results effectively to non-technical audiences. **MVP++** could explore **live data integration** for training scenarios; however, **data sovereignty and regulatory constraints** may pose significant challenges.

## If I Continued

These ideas were deliberately left out, so the project could be finished and its claims checked:

- Choose models with a time-based split, not only check the winner with one
- Check performance by region and nationality
- Calibrate the confidence scores
- Tune the gradient boosting settings
- Add features known before the outcome, after checking each one for leakage
- Compare newer data, if a license allows it

## License

The code is under the [MIT License](LICENSE). The GTD data has its own terms and is not included.
