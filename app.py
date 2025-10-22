import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
import joblib

st.title("Employee Attrition Predictor (HR Dashboard)")

# Sidebar
st.sidebar.header("Upload your files")
train_file = st.sidebar.file_uploader("Upload train.csv", type="csv")
test_file = st.sidebar.file_uploader("Upload test.csv", type="csv")
sample_file = st.sidebar.file_uploader("Upload sample_submission.csv", type="csv")

if st.sidebar.button("Train & Predict") and train_file and test_file and sample_file:
    # Load data
    train = pd.read_csv(train_file)
    test = pd.read_csv(test_file)
    sample_submission = pd.read_csv(sample_file)
    
    drop_cols = ['MMMM-YY', 'Dateofjoining', 'LastWorkingDate', 'Joining Designation']
    features = [col for col in train.columns if col not in drop_cols + ['Emp_ID', 'Target']]
    
    # Impute missing values
    imputer = SimpleImputer(strategy='most_frequent')
    train[features] = imputer.fit_transform(train[features])
    test[features] = imputer.transform(test[features])
    
    # Encode categorical features
    cat_cols = train[features].select_dtypes(include=['object']).columns
    for col in cat_cols:
        le = LabelEncoder()
        train[col] = le.fit_transform(train[col])
        test[col] = le.transform(test[col])

    X = train[features]
    y = train['Target']

    # Train model
    clf = RandomForestClassifier(n_estimators=200, max_depth=12, class_weight='balanced', random_state=42)
    clf.fit(X, y)
    
    # Predict
    test_pred = clf.predict(test[features])
    submission = sample_submission.copy()
    submission['Target'] = test_pred

    st.success("Prediction complete! Download your submission file below.")
    st.download_button(
        label="Download Prediction CSV",
        data=submission.to_csv(index=False),
        file_name="employee_attrition_submission.csv",
        mime="text/csv"
    )

    # Show feature importances
    st.header("Feature Importances")
    fi = pd.DataFrame({'Feature': features, 'Importance': clf.feature_importances_})
    st.dataframe(fi.sort_values(by='Importance', ascending=False))

st.sidebar.info("Upload train, test, and sample submission files. Click 'Train & Predict' to generate predictions.")