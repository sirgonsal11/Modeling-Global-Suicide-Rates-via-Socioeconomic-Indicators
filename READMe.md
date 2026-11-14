/Data Preprocessing/: Contains all relevant code and data (.csv files) for preprocessing the Kaggle datasets

/Data Preprocessing/Original/: Contains the 2 original datasets pulled from Kaggle, namely, Mental health Depression disorder Data.csv and global_suicide_rates_real_who_worldbank.csv

/Data Preprocessing/Original/Mental health Depression disorder Data.csv: Dataset containing the prevalence of various mental disorders across countries and by year 

/Data Preprocessing/Original/global_suicide_rates_real_who_worldbank.csv Dataset containing suicide rates across countries and by year

/Data Preprocessing/Cleaned/: Contains the cleaned and processed datasets after running Data-Cleaning.ipynb

/Data Preprocessing/Cleaned/mental_health.csv: This is the Mental health Depression disorder Data.csv after being preprocessed

/Data Preprocessing/Cleaned/suicide_cleaned.csv: This is the global_suicide_rates_real_who_worldbank.csv dataset after being preprocessed

/Data Preprocessing/Cleaned/merged.csv: This is the merged dataset of mental_health.csv and suicide_cleaned.csv, which merged on conditions country code and year

/Data Preprocessing/Data-Cleaning.ipynb: This is the data cleaning script. In this, the mental health data is stripped of nulls, non-country entries (regional aggregates and “World”), and the index column, while the suicide data is filtered to 2017 and earlier, “both sexes” rows only, and has unneeded columns dropped. It also engineers new features (GDP-based income brackets with an “Ultra High Income” outlier tier, and a population-size classification via IQR), then merges everything on country code and year into cleaned CSVs

merged.csv: The same as /Data Preprocessing/Cleaned/merged.csv, just copied over for simplicity

algorithms.py: This script predicts country-level suicide rates (per 100k) from the cleaned merged.csv dataset, using mental health prevalence rates (e.g., depression, anxiety, bipolar, schizophrenia, eating, drug, and alcohol use disorders), year, and GDP per capita as features. It trains and compares a Ridge Regression model and a Random Forest Regressor on an 80/20 train/test split, evaluating each with R² and RMSE. It also generates visualizations of actual vs. predicted rates, feature importance for both models, and a side-by-side performance comparison. 
