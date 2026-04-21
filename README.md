# Wael Project

## Project Overview
This project is a machine learning pipeline for customer service interaction data. It includes data loading, preprocessing, feature engineering, feature selection, model training, evaluation, and a Streamlit interface.

The main objectives are:
- Analyze customer interaction data from `customer_service_interactions.csv`
- Build classification models for `resolution_status`
- Build a regression model for `customer_satisfaction`
- Apply unsupervised clustering with K-Means
- Provide a simple Streamlit dashboard for interactive results

## Project Structure
The project files are organized as follows:

- `customer_service_interactions.csv`: Primary dataset
- `ml_pipeline.py`: Main implementation of the data pipeline and models
- `index.py`: CLI entry point to run the full pipeline
- `streamlit_app.py`: Streamlit dashboard for interactive exploration
- `inspect_data.py`: Simple dataset inspection helper
- `Untitled-1.ipynb`: Jupyter Notebook for exploratory data analysis and preprocessing
- `notebook_explanation.md`: Written explanation of the notebook workflow
- `requirements.txt`: Python dependency list
- `.venv/`: Optional local virtual environment directory
- `.gitignore`: Git ignore rules

## Tools and Libraries Used
This project uses the following tools and Python libraries:

- Python 3.x
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- streamlit

## What Has Been Implemented
### Data preprocessing
- Load CSV data from `customer_service_interactions.csv`
- Parse and extract features from the `timestamp` column
- Convert boolean values in `follow_up_required` to numeric form
- Drop unused ID columns: `interaction_id`, `customer_id`, and raw `timestamp`
- Handle missing data using median and mode imputation
- Encode categorical variables using one-hot encoding

### Feature selection
- `SelectKBest` feature selection using `chi2`
- Correlation-based feature importance ranking

### Machine learning models
#### Classification
- Decision Tree classifier
- Naive Bayes classifier
- Neural Network classifier (`MLPClassifier`)

#### Regression
- Linear Regression for predicting `customer_satisfaction`

#### Clustering
- K-Means clustering with 3 clusters

### Evaluation metrics
- Accuracy
- Precision
- Recall
- F1 score
- Confusion matrix
- Mean Squared Error (MSE)
- Mean Absolute Error (MAE)
- R-squared (R²)
- K-Means inertia

## How to Set Up
### 1. Create a Python virtual environment
Open PowerShell and run:

```powershell
cd d:\wael_project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

## How to Run the Project
### Option 1: Run the full pipeline

```powershell
python index.py
```

This will execute the complete pipeline and print classification, regression, and clustering results.

### Option 2: Open the Streamlit dashboard

```powershell
streamlit run streamlit_app.py
```

Then open the URL shown in the terminal to use the interactive dashboard.

### Option 3: Use the Jupyter Notebook

```powershell
python -m notebook
```

Open `Untitled-1.ipynb` for exploratory data analysis and preprocessing.

## Recommended Workflow
1. Activate the virtual environment.
2. Install the requirements.
3. Run `python index.py` to verify the pipeline.
4. Run `streamlit run streamlit_app.py` for the dashboard.
5. Optionally explore `Untitled-1.ipynb` for more detailed analysis.

## Notes
- Default classification target: `resolution_status`
- Default regression target: `customer_satisfaction`
- The project currently uses only `customer_service_interactions.csv`

## Future Improvements
- Add model persistence with `joblib`
- Add hyperparameter tuning for classifiers
- Add more classification models such as Random Forest or XGBoost
- Improve the Streamlit UI with charts and tables
- Add a separate folder structure for scripts and notebooks
