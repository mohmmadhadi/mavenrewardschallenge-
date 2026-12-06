# Maven Rewards Challenge: Customer Segmentation & Offer Recommendation

A statistical learning project exploring customer behavior, promotional offer engagement, and spending patterns using the Maven Rewards dataset. The project applies both supervised and unsupervised machine learning techniques in R to identify customer segments and investigate offer preferences.

## Project Overview

The objective of this project is to analyze customer demographics, purchasing behavior, and interactions with promotional offers to extract meaningful insights and develop data-driven customer profiles.

The analysis follows two complementary approaches:

- **Unsupervised Learning:** Identifying customer segments based on demographic characteristics, transaction behavior, spending patterns, and engagement with promotional offers.
- **Supervised Learning:** Developing classification models to predict customers' preferred promotional offer types based on their historical characteristics and behavior.

## Analytical Workflow

### 1. Data Preparation & Feature Engineering

The initial stage involves integrating three datasets:

- **Customers:** Demographic information, including age, gender, income, and membership date.
- **Events:** Customer activity records, including transactions and offer-related interactions.
- **Offers:** Promotional offer characteristics and types.

Key preprocessing steps include:

- Extracting structured information from event records.
- Integrating customer, event, and offer datasets.
- Handling missing values and inconsistent data.
- Engineering behavioral features, including offer completion rates, viewing rates, transaction frequency, average spending, total spending, and transaction recency.
- Calculating membership duration and time-related engagement features.

Separate analytical datasets are prepared for supervised and unsupervised learning.

### 2. Unsupervised Learning: Customer Segmentation

The unsupervised analysis focuses on discovering meaningful customer groups without predefined target labels.

The methodology includes:

- Exploratory Data Analysis (EDA).
- Outlier detection and treatment using the Interquartile Range (IQR) method.
- Feature standardization and correlation analysis.
- Principal Component Analysis (PCA) for dimensionality reduction.
- Hierarchical clustering using complete linkage.
- K-Means clustering, with the Elbow Method to investigate the appropriate number of clusters.
- K-Means clustering on PCA-transformed features.
- Visualization and interpretation of customer segments based on spending and transaction behavior.

The resulting segments provide a basis for understanding differences in customer engagement and purchasing patterns.

### 3. Supervised Learning: Offer Preference Classification

The supervised analysis investigates whether customer characteristics and behavioral patterns can help predict their preferred promotional offer type.

The target variable, `preferred_offer_type`, is constructed from customers' historical offer completion behavior, distinguishing between:

- Buy One Get One (BOGO)
- Discount
- Informational offers

The modeling workflow includes:

- Categorical feature encoding and feature engineering.
- Membership duration and demographic categorization.
- Construction of a target variable from historical offer interactions.
- Exclusion of target-derived variables to reduce data leakage.
- Stratified training and testing split (80/20).
- Preprocessing pipelines for missing-value imputation, encoding, scaling, and removal of constant features.
- Classification model development and hyperparameter optimization.

The objective is to evaluate how effectively customer profiles and behavioral information can explain and predict offer preferences.

## Repository Structure

```text
mavenrewardschallenge-/
│
├── Raw Dataset/
│   ├── customers.csv
│   ├── events.csv
│   └── offers.csv
│
├── After Manipulation/
│   ├── supervised.csv
│   └── unsupervised.csv
│
├── Statistical learning personal project - Data Manipulation.R
│
├── Supervised part.R
│
├── Unsupervised part.R
│
└── Statistical_Learning_Mohammadhadi Shahhosseini.pdf
```

## Technologies & Libraries

**Programming Language**
- R

**Data Manipulation**
- dplyr
- tidyr
- tidyverse
- data.table

**Data Visualization**
- ggplot2
- ggplot2-based PCA and clustering visualizations
- ggcorrplot
- factoextra
- gridExtra
- scales

**Statistical Learning & Machine Learning**
- mlr3
- mlr3learners
- mlr3tuning
- mlr3pipelines
- paradox
- XGBoost
- caret
- cluster

## Getting Started

### Prerequisites

Install [R](https://cran.r-project.org/) and preferably [RStudio](https://posit.co/download/rstudio-desktop/).

Install the required packages:

```r
install.packages(c(
  "dplyr",
  "tidyr",
  "tidyverse",
  "data.table",
  "ggplot2",
  "cluster",
  "factoextra",
  "ggcorrplot",
  "gridExtra",
  "scales",
  "xgboost",
  "caret",
  "Matrix",
  "mlr3",
  "mlr3verse",
  "mlr3learners",
  "mlr3tuning",
  "mlr3pipelines",
  "paradox",
  "nnet"
))
```

### Running the Project

Clone the repository:

```bash
git clone https://github.com/mohmmadhadi/mavenrewardschallenge-.git

cd mavenrewardschallenge-
```

Run the scripts in the following order:

1. **Data Manipulation:** Execute `Statistical learning personal project - Data Manipulation.R` to process the raw datasets, engineer features, and generate the supervised and unsupervised analytical datasets.
2. **Unsupervised Learning:** Execute `Unsupervised part.R` to perform exploratory analysis, dimensionality reduction, and customer clustering.
3. **Supervised Learning:** Execute `Supervised part.R` to prepare the classification dataset, train models, and evaluate offer preference prediction.

**Important:** The original scripts contain local file paths. Update the dataset loading and output paths to match your local repository directory before execution. The analytical datasets should be generated by the data manipulation script before running the subsequent analyses.

## Project Deliverable

The repository also includes the accompanying project report:

`Statistical_Learning_Mohammadhadi Shahhosseini.pdf`

It documents the academic project and its statistical learning approach.

## Author

**Mohammadhadi Shahhosseini**

MSc Student in Data Science for Economics  
University of Milan (Università degli Studi di Milano)

[GitHub Profile](https://github.com/mohmmadhadi)

---

*This project was developed as part of a Statistical Learning course project, applying statistical analysis and machine learning methods to customer analytics and promotional offer behavior.*
