# Data Preprocessing & EDA Pipeline

This document describes the workflow implemented in the `Untitled-1.ipynb` Jupyter Notebook. 

The notebook serves as **Phase 1** of a Machine Learning project. Its main purpose is to ingest a raw customer service dataset (`customer_service_interactions.csv`), explore its characteristics, clean the data, and transform it into a standardized format ready for predictive modeling.

## Step-by-Step Workflow

### 1. Loading the Data & EDA (Exploratory Data Analysis)
- **Data Ingestion**: Reads the CSV file using Pandas.
- **Initial Inspection**: Displays the first/last few rows, dataset shape, and data types.
- **Visualization**: Generates a bar chart to visualize the relationship between query types and response times.

### 2. Handling Missing Values
- **Detection**: Checks for null/empty values across all columns.
- **Imputation/Dropping**: Drops rows with missing categorical data and fills missing numerical data using the arithmetic mean (Average) of the respective columns.

### 3. Data Cleaning (Outlier Removal)
- **Visualization**: Creates boxplots for all numeric variables to visually identify anomalies.
- **IQR Method**: Employs the Interquartile Range (IQR) statistical method to programmatically filter out extreme outliers that might skew an AI model.

### 4. Correlation Analysis
- **Heatmap**: Calculates the Pearson correlation coefficient between all numeric features and plots them on a Seaborn heatmap.
- **Purpose**: Helps identify redundant features (highly correlated with each other) or uncover variables with strong relationships to target metrics.

### 5. Feature Engineering
- **Date Extraction**: Parses the raw `timestamp` column and splits it into discrete mathematical components (`year`, `month`, `day`, `day_of_week`) so algorithms can recognize time-based patterns.
- **Feature Dropping**: Removes meaningless identifiers (like `interaction_id` and `customer_id`) that carry no predictive power.

### 6. Categorical to Numerical Feature Conversion
- **One-Hot Encoding**: Machine learning models require numeric inputs. This step converts standard text categories (e.g., `region`, `device_type`) into binary variables (0s and 1s) using Pandas' `get_dummies` function.

### 7. Feature Scaling
- **Standardization**: Applies Scikit-Learn's `StandardScaler` to the dataset.
- **Purpose**: Normalizes the range of numerical columns (like response times and costs) so they share a standard normal distribution (mean=0, variance=1), preventing features with naturally larger numbers from overpowering the algorithm.

### 8. Feature Selection
- **Target Selection**: Automatically identifies the best target variable (e.g., `resolution_status`).
- **SelectKBest (ANOVA)**: Uses the ANOVA F-value (`f_classif`) method to score all features against the target variable.
- **Filtering**: Filters out features with zero variance (constants) and outputs the **Top 10 most predictive features** to be used in model training.
