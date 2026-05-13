import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# Machine Learning Algorithms
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# ==========================================
# 1. LOAD THE DATA
# ==========================================
print("--- Loading Datasets ---")
# Check if the real data exists, otherwise we gracefully alert the user
if not os.path.exists('data/train.csv'):
    raise FileNotFoundError("Please place 'train.csv' inside a folder named 'data' in your workspace.")

train_df = pd.read_csv('data/train.csv')
print(f"Dataset loaded successfully! Shape: {train_df.shape}\n")


# ==========================================
# 2. DATA CLEANING & FEATURE ENGINEERING
# ==========================================
def preprocess_data(df):
    # Make a copy to avoid warnings
    data = df.copy()
    
    # Extract Title from Name (e.g., Mr, Mrs, Miss, Master)
    data['Title'] = data['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
    # Group rare titles
    rare_titles = ['Dr', 'Rev', 'Col', 'Major', 'Mlle', 'Countess', 'Ms', 'Lady', 'Jonkheer', 'Don', 'Mme', 'Capt', 'Sir']
    data['Title'] = data['Title'].replace(rare_titles, 'Rare')
    data['Title'] = data['Title'].replace({'Mlle': 'Miss', 'Ms': 'Miss', 'Mme': 'Mrs'})
    
    # Impute missing Age based on the median age of their Title group
    data['Age'] = data.groupby('Title')['Age'].transform(lambda x: x.fillna(x.median()))
    
    # Impute missing Embarked with the most common port ('S')
    data['Embarked'] = data['Embarked'].fillna('S')
    
    # Impute missing Fare with the median
    data['Fare'] = data['Fare'].fillna(data['Fare'].median())
    
    # Create FamilySize feature
    data['FamilySize'] = data['SibSp'] + data['Parch'] + 1
    
    # Create IsAlone feature
    data['IsAlone'] = 0
    data.loc[data['FamilySize'] == 1, 'IsAlone'] = 1
    
    # Drop columns we won't use for modeling
    columns_to_drop = ['PassengerId', 'Name', 'Ticket', 'Cabin']
    data = data.drop(columns=columns_to_drop, errors='ignore')
    
    # One-Hot Encode Categorical Variables (Gender, Embarked, Title)
    data = pd.get_dummies(data, columns=['Sex', 'Embarked', 'Title'], drop_first=True)
    
    return data

print("--- Preprocessing and Cleaning Data ---")
processed_df = preprocess_data(train_df)
print(f"Processed Dataset Shape: {processed_df.shape}\n")


# ==========================================
# 3. SPLIT DATA INTO TRAIN/TEST SETS
# ==========================================
X = processed_df.drop('Survived', axis=1)
y = processed_df['Survived']

# Split: 80% Train, 20% Validation/Test
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale continuous numerical features (Age, Fare, FamilySize)
scaler = StandardScaler()
features_to_scale = ['Age', 'Fare', 'FamilySize']
X_train[features_to_scale] = scaler.fit_transform(X_train[features_to_scale])
X_val[features_to_scale] = scaler.transform(X_val[features_to_scale])


# ==========================================
# 4. TRAINING & EVALUATING VARIOUS MODELS
# ==========================================
print("--- Training Baseline Models ---")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Support Vector Machine": SVC(probability=True, random_state=42)
}

results = []

for name, model in models.items():
    # Fit model
    model.fit(X_train, y_train)
    # Predict
    preds = model.predict(X_val)
    
    # Calculate Metrics
    acc = accuracy_score(y_val, preds)
    prec = precision_score(y_val, preds)
    rec = recall_score(y_val, preds)
    f1 = f1_score(y_val, preds)
    
    results.append({
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1
    })

# Display model comparison table
comparison_df = pd.DataFrame(results)
print("\n=== Initial Model Comparison ===")
print(comparison_df.to_string(index=False))
print("================================\n")


# ==========================================
# 5. HYPERPARAMETER TUNING (Random Forest)
# ==========================================
print("--- Hyperparameter Tuning (Random Forest) ---")

# Define grid parameters
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

# Run Grid Search
rf = RandomForestClassifier(random_state=42)
grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=5, n_jobs=-1, scoring='accuracy')
grid_search.fit(X_train, y_train)

best_rf = grid_search.best_estimator_
print(f"Best Parameters Found: {grid_search.best_params_}")

# Evaluate Tuned Model
tuned_preds = best_rf.predict(X_val)
tuned_acc = accuracy_score(y_val, tuned_preds)
tuned_prec = precision_score(y_val, tuned_preds)
tuned_rec = recall_score(y_val, tuned_preds)
tuned_f1 = f1_score(y_val, tuned_preds)

print("\n=== Tuned Random Forest Metrics ===")
print(f"Accuracy:  {tuned_acc:.4f}")
print(f"Precision: {tuned_prec:.4f}")
print(f"Recall:    {tuned_rec:.4f}")
print(f"F1-Score:  {tuned_f1:.4f}")
print("===================================\n")

# Detailed classification report
print("Detailed Classification Report for Tuned Model:")
print(classification_report(y_val, tuned_preds))
# ==========================================
# 6. GENERATE KAGGLE SUBMISSION
# ==========================================
print("\n--- Processing Test Dataset for Kaggle Submission ---")

# 1. Load the official Kaggle test data
if not os.path.exists('data/test.csv'):
    print("Warning: 'data/test.csv' not found. Cannot generate submission file.")
else:
    test_df = pd.read_csv('data/test.csv')
    passenger_ids = test_df['PassengerId']  # Keep this to build the final submission file
    
    # 2. Run the exact same preprocessing on the test set
    processed_test = preprocess_data(test_df)
    
    # 3. Align columns
    # Because of One-Hot Encoding, test data might have slightly different columns 
    # than train data (e.g., if a rare title exists in train but not in test).
    # We ensure the test set has the exact same columns as the training features (X).
    processed_test = processed_test.reindex(columns=X.columns, fill_value=0)
    
    # 4. Scale the continuous features using the scaler we trained on X_train
    processed_test[features_to_scale] = scaler.transform(processed_test[features_to_scale])
    
    # 5. Generate predictions using our Tuned Random Forest Model
    test_predictions = best_rf.predict(processed_test)
    
    # 6. Create the submission DataFrame in the exact format Kaggle requires
    submission = pd.DataFrame({
        "PassengerId": passenger_ids,
        "Survived": test_predictions
    })
    
    # 7. Save to CSV
    submission_file_path = 'data/submission.csv'
    submission.to_csv(submission_file_path, index=False)
    
    print(f"Success! Submission file generated and saved to: {submission_file_path}")
    print("Preview of submission file:")
    print(submission.head())