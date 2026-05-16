# ==========================================
# DIABETES PREDICTION SYSTEM
# Logistic Regression + SVM + Decision Tree
# Random Forest + KNN + Naive Bayes
# Clean Final Version
# Using Only 3 Features:
# Glucose, BMI, Age
# ==========================================

# =========================
# IMPORT LIBRARIES
# =========================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

# Metrics
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =========================
# LOAD DATASET
# =========================

df = pd.read_csv("diabetes.csv")

# =========================
# DISPLAY DATASET
# =========================

print("\n============================")
print("FIRST 5 ROWS")
print("============================")

print(df.head())

# =========================
# DATA CLEANING
# =========================

# Remove duplicate rows
df = df.drop_duplicates()

# Standardize column names
df.columns = [
    col.strip().replace(" ", "_").lower()
    for col in df.columns
]

# Replace invalid zeros with NaN
cols_with_zero = ['glucose', 'bmi']

for col in cols_with_zero:

    df[col] = df[col].replace(0, np.nan)

# Fill NaN values with median
for col in cols_with_zero:

    median_value = df[col].median()

    df[col] = df[col].fillna(median_value)

# =========================
# CHECK MISSING VALUES
# =========================

print("\n============================")
print("MISSING VALUES")
print("============================")

print(df.isnull().sum())

# =========================
# SELECT FEATURES & TARGET
# =========================

# Features
X = df[['glucose', 'bmi', 'age']]

# Target
y = df['outcome']

# =========================
# TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# FEATURE SCALING
# =========================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

# =========================
# INITIALIZE MODELS
# =========================

# Logistic Regression
logistic_model = LogisticRegression()

# SVM
svm_model = SVC(
    kernel='linear',
    probability=True
)

# Decision Tree
decision_tree_model = DecisionTreeClassifier(
    random_state=42,
    max_depth=4
)

# Random Forest
random_forest_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    max_depth=5
)

# KNN
knn_model = KNeighborsClassifier(
    n_neighbors=5
)

# Naive Bayes
naive_bayes_model = GaussianNB()

# =========================
# TRAIN MODELS
# =========================

logistic_model.fit(
    X_train_scaled,
    y_train
)

svm_model.fit(
    X_train_scaled,
    y_train
)

decision_tree_model.fit(
    X_train,
    y_train
)

random_forest_model.fit(
    X_train,
    y_train
)

knn_model.fit(
    X_train_scaled,
    y_train
)

naive_bayes_model.fit(
    X_train_scaled,
    y_train
)

# =========================
# PREDICTIONS
# =========================

logistic_pred = logistic_model.predict(
    X_test_scaled
)

svm_pred = svm_model.predict(
    X_test_scaled
)

decision_tree_pred = decision_tree_model.predict(
    X_test
)

random_forest_pred = random_forest_model.predict(
    X_test
)

knn_pred = knn_model.predict(
    X_test_scaled
)

naive_bayes_pred = naive_bayes_model.predict(
    X_test_scaled
)

# =========================
# ACCURACY SCORES
# =========================

logistic_acc = accuracy_score(
    y_test,
    logistic_pred
)

svm_acc = accuracy_score(
    y_test,
    svm_pred
)

decision_tree_acc = accuracy_score(
    y_test,
    decision_tree_pred
)

random_forest_acc = accuracy_score(
    y_test,
    random_forest_pred
)

knn_acc = accuracy_score(
    y_test,
    knn_pred
)

naive_bayes_acc = accuracy_score(
    y_test,
    naive_bayes_pred
)

print("\n============================")
print("MODEL ACCURACY")
print("============================")

print(f"Logistic Regression : {logistic_acc:.2f}")
print(f"SVM                 : {svm_acc:.2f}")
print(f"Decision Tree       : {decision_tree_acc:.2f}")
print(f"Random Forest       : {random_forest_acc:.2f}")
print(f"KNN                 : {knn_acc:.2f}")
print(f"Naive Bayes         : {naive_bayes_acc:.2f}")

# =========================
# CLASSIFICATION REPORTS
# =========================

models_reports = {
    "Logistic Regression": logistic_pred,
    "SVM": svm_pred,
    "Decision Tree": decision_tree_pred,
    "Random Forest": random_forest_pred,
    "KNN": knn_pred,
    "Naive Bayes": naive_bayes_pred
}

for model_name, predictions in models_reports.items():

    print("\n============================")
    print(f"{model_name.upper()} REPORT")
    print("============================")

    print(classification_report(
        y_test,
        predictions
    ))

# =========================
# CONFUSION MATRICES
# =========================

confusion_matrices = {
    "Logistic Regression": confusion_matrix(
        y_test,
        logistic_pred
    ),

    "SVM": confusion_matrix(
        y_test,
        svm_pred
    ),

    "Decision Tree": confusion_matrix(
        y_test,
        decision_tree_pred
    ),

    "Random Forest": confusion_matrix(
        y_test,
        random_forest_pred
    ),

    "KNN": confusion_matrix(
        y_test,
        knn_pred
    ),

    "Naive Bayes": confusion_matrix(
        y_test,
        naive_bayes_pred
    )
}

# =========================
# ACCURACY COMPARISON GRAPH
# =========================

models = [
    "Logistic Regression",
    "SVM",
    "Decision Tree",
    "Random Forest",
    "KNN",
    "Naive Bayes"
]

accuracies = [
    logistic_acc,
    svm_acc,
    decision_tree_acc,
    random_forest_acc,
    knn_acc,
    naive_bayes_acc
]

plt.figure(figsize=(12, 6))

bars = plt.bar(models, accuracies)

plt.title("Model Accuracy Comparison")

plt.xlabel("Models")

plt.ylabel("Accuracy")

plt.ylim(0, 1)

# Show accuracy values
for i, value in enumerate(accuracies):

    plt.text(
        i,
        value + 0.02,
        f"{value:.2f}",
        ha='center',
        fontsize=11
    )

plt.xticks(rotation=10)

plt.show()

# =========================
# CONFUSION MATRIX VISUALIZATION
# =========================

fig, axes = plt.subplots(
    2,
    3,
    figsize=(18, 10)
)

axes = axes.flatten()

for ax, (title, cm) in zip(
    axes,
    confusion_matrices.items()
):

    im = ax.imshow(cm, cmap='Blues')

    ax.set_title(title)

    ax.set_xlabel("Predicted")

    ax.set_ylabel("Actual")

    ax.set_xticks([0, 1])

    ax.set_yticks([0, 1])

    ax.set_xticklabels([
        "No Diabetes",
        "Diabetes"
    ])

    ax.set_yticklabels([
        "No Diabetes",
        "Diabetes"
    ])

    # Add values inside boxes
    for i in range(cm.shape[0]):

        for j in range(cm.shape[1]):

            ax.text(
                j,
                i,
                cm[i, j],
                ha='center',
                va='center',
                fontsize=14
            )

plt.tight_layout()

plt.show()

# =========================
# USER INPUT PREDICTION
# =========================

print("\n===================================")
print("DIABETES PREDICTION SYSTEM")
print("===================================")

# Take user inputs
glucose = float(
    input("Enter Glucose Level: ")
)

bmi = float(
    input("Enter BMI: ")
)

age = float(
    input("Enter Age: ")
)

# Create dataframe with feature names
user_data = pd.DataFrame(
    [[glucose, bmi, age]],
    columns=['glucose', 'bmi', 'age']
)

# Scale input data
user_data_scaled = scaler.transform(
    user_data
)

# =========================
# MODEL PREDICTIONS
# =========================

predictions = {

    "Logistic Regression":
    logistic_model.predict(user_data_scaled),

    "SVM":
    svm_model.predict(user_data_scaled),

    "Decision Tree":
    decision_tree_model.predict(user_data),

    "Random Forest":
    random_forest_model.predict(user_data),

    "KNN":
    knn_model.predict(user_data_scaled),

    "Naive Bayes":
    naive_bayes_model.predict(user_data_scaled)
}

# =========================
# DISPLAY RESULTS
# =========================

print("\n===================================")
print("PREDICTION RESULTS")
print("===================================")

for model_name, prediction in predictions.items():

    if prediction[0] == 1:

        print(
            f"{model_name:<20}: Diabetes Detected"
        )

    else:

        print(
            f"{model_name:<20}: No Diabetes"
        )

# =========================
# BEST MODEL
# =========================

accuracy_dict = {
    "Logistic Regression": logistic_acc,
    "SVM": svm_acc,
    "Decision Tree": decision_tree_acc,
    "Random Forest": random_forest_acc,
    "KNN": knn_acc,
    "Naive Bayes": naive_bayes_acc
}

best_model = max(
    accuracy_dict,
    key=accuracy_dict.get
)

print("\n============================")
print("BEST PERFORMING MODEL")
print("============================")

print(
    f"{best_model} "
    f"with accuracy "
    f"{accuracy_dict[best_model]:.2f}"
)

# =========================
# END OF PROJECT
# =========================

print("\n============================")
print("PROJECT COMPLETED SUCCESSFULLY")
print("============================")