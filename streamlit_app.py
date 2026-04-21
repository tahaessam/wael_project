import streamlit as st
from sklearn.preprocessing import StandardScaler
from ml_pipeline import load_data, preprocess_data, encode_features, run_all, select_features_chi2, select_features_correlation, train_classification_models, prepare_regression_data, train_regression_model, train_clustering

st.set_page_config(page_title="Wael Project ML App", layout="wide")

st.title("Wael Project: ML Model Explorer")
st.write("Interactive dashboard for customer service data with classification, regression, and clustering.")

if st.sidebar.button("Run full pipeline"):
    summary = run_all()
    st.sidebar.success("Pipeline finished")
else:
    summary = None

with st.expander("1. Project Data"):
    df = load_data()
    st.write(df.head(10))
    st.write("Number of rows:", df.shape[0])
    st.write("Number of columns:", df.shape[1])

with st.expander("2. Data Preparation"):
    df_preprocessed = preprocess_data(df)
    st.write(df_preprocessed.head(10))
    st.write("Columns after preprocessing:", df_preprocessed.columns.tolist())

with st.expander("3. Feature Selection"):
    X_class, y_class, _ = encode_features(df_preprocessed)
    chi2_selected, _ = select_features_chi2(X_class, y_class, k=10)
    corr_selected, _ = select_features_correlation(df_preprocessed)
    st.write("Chi2 selected features:", chi2_selected)
    st.write("Correlation selected features:", corr_selected)

with st.expander("4. Model Results"):
    if summary is not None:
        st.write("### Classification Results")
        for model_name, metrics in summary["classification_results"].items():
            st.subheader(model_name)
            st.write(f"Accuracy: {metrics['accuracy']:.4f}")
            st.write(f"Precision: {metrics['precision']:.4f}")
            st.write(f"Recall: {metrics['recall']:.4f}")
            st.write(f"F1 Score: {metrics['f1']:.4f}")
            st.write("Confusion Matrix:")
            st.write(metrics["confusion_matrix"])

        st.write("### Regression Results")
        st.write(f"MSE: {summary['regression_results']['mse']:.4f}")
        st.write(f"MAE: {summary['regression_results']['mae']:.4f}")
        st.write(f"R2: {summary['regression_results']['r2']:.4f}")

        st.write("### Clustering Results")
        st.write(f"Inertia: {summary['clustering_results']['inertia']:.4f}")
        st.write("Number of cluster centers:", len(summary['clustering_results']['cluster_centers']))
    else:
        st.info("Click 'Run full pipeline' in the sidebar to view results.")

