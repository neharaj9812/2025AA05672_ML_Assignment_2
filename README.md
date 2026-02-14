Problem Statement

The objective of this project is to build and compare multiple machine learning classification models to predict whether a customer will subscribe to a term deposit (y) based on demographic and campaign-related features.

The project covers the complete end-to-end ML workflow:

- Data preprocessing and feature engineering  
- Model training  
- Model evaluation using multiple metrics  
- Building an interactive Streamlit web application  
- Deploying the app on Streamlit Community Cloud  

Dataset description

Dataset: Bank Marketing Dataset (UCI Machine Learning Repository)  
File used: bank-full.csv  
Rows: 45,211  
Target: y (encoded as: yes=1, no=0)  
Features: 15 input features after dropping duration  

Duration was dropped before training because the value is only known after the call ends. Including it would cause target leakage and produce unrealistic performance results.

Models used:

The following 6 models were trained and evaluated on the same dataset using an 80/20 stratified train-test split (random_state=42). One-hot encoding was applied to categorical features. StandardScaler was used only for Logistic Regression, KNN, and Naive Bayes.

Models:

- Logistic Regression  
- Decision Tree Classifier  
- K-Nearest Neighbors (KNN)  
- Naive Bayes (Gaussian)  
- Random Forest (Ensemble)  
- XGBoost (Ensemble)  

Each model was evaluated using:

- Accuracy  
- AUC Score  
- Precision  
- Recall  
- F1 Score  
- Matthews Correlation Coefficient (MCC)  

Comparison Table:

| Model Name           | Accuracy | AUC    | Precision | Recall | F1     | MCC    |
|---------------------|---------|--------|----------|--------|--------|--------|
| Logistic Regression | 0.7555  | 0.7722 | 0.2667   | 0.6229 | 0.3735 | 0.2856 |
| Decision Tree       | 0.8401  | 0.6012 | 0.3060   | 0.2892 | 0.2974 | 0.2073 |
| KNN                 | 0.8886  | 0.7039 | 0.5560   | 0.2391 | 0.3344 | 0.3144 |
| Naive Bayes         | 0.8452  | 0.7516 | 0.3708   | 0.4641 | 0.4123 | 0.3271 |
| Random Forest       | 0.8931  | 0.7901 | 0.6304   | 0.2079 | 0.3127 | 0.3200 |
| XGBoost             | 0.8972  | 0.7930 | 0.6416   | 0.2741 | 0.3841 | 0.3744 |

Observation about model performance

| Model Name           | Observation |
|---------------------|-------------|
| Logistic Regression | Achieved the highest recall, indicating strong sensitivity in identifying potential subscribers. However precision is relatively low, leading to more false positives. |
| Decision Tree       | Exhibited moderate performance but lower AUC and MCC compare to ensemble models, suggesting weaker generalisation. |
| KNN                 | Demonstrated high accuracy and precision but lower recall, indicating conservative positive predictions. |
| Naive Bayes         | Provided a balanced trade-off between precision and recall. Performance was resonable despite independence assumptions. |
| Random Forest       | High overall accuracy and precision but limited recall for minority class, thereby missing many actual positive cases. |
| XGBoost             | Delivered the best overall performance based on AUC and MCC. It provides the most balanced and reliable results among all models. |

