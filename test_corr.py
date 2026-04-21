from ml_pipeline import select_features_correlation, preprocess_data, load_data

df = load_data()
df = preprocess_data(df)
selected, _ = select_features_correlation(df)
print('Correlation features:', selected[:5])