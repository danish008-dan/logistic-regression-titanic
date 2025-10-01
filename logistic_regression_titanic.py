# Titanic Data Analysis, Cleaning & Logistic Regression (fixed warnings)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Load dataset
# Update path if your file name is different
train = pd.read_csv("titanic_train (1) (3).csv")

# Quick look of first 5 rows
print(train.head())

# Missing values summary
print("\nMissing values before cleaning:")
print(train.isnull().sum())

# Visualize missing values
sns.heatmap(train.isnull(), yticklabels=False, cbar=False, cmap='viridis')
plt.show()

# Impute Age (avoid FutureWarning)
# Use row-based access so we don't use integer-position indexing on a Series
def impute_age(row):
    # row is a Series with keys 'Age' and 'Pclass'
    if pd.isnull(row['Age']):
        if row['Pclass'] == 1:
            return 37
        elif row['Pclass'] == 2:
            return 29
        else:
            return 24
    else:
        return row['Age']

# Apply imputation
train['Age'] = train.apply(impute_age, axis=1)

# Drop columns with many missing values and any remaining NA
train.drop('Cabin', axis=1, inplace=True)   # too many missing values
train.dropna(inplace=True)                        # drop rows with remaining missing values (e.g., Embarked)

# Create dummy variables (ensure numeric dtype)
sex = pd.get_dummies(train['Sex'], drop_first=True).astype(int)          # column e.g. 'male'
embark = pd.get_dummies(train['Embarked'], drop_first=True).astype(int)  # columns e.g. 'Q','S'

# Concat dummy vars
train = pd.concat([train, sex, embark], axis=1)

# Drop original categorical/irrelevant columns
train.drop(['Sex', 'Embarked', 'Name', 'Ticket'], axis=1, inplace=True)
train.drop('PassengerId', axis=1, inplace=True)

# Ensure dummy columns are integers (just to be safe)
dummy_cols = list(sex.columns) + list(embark.columns)
train[dummy_cols] = train[dummy_cols].astype(int)

print("\nCleaned data head:")
print(train.head())

# Prepare features and target
X = train.drop('Survived', axis=1)
y = train['Survived']

# Train-test split (70% train, 30% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train Logistic Regression
logmodel = LogisticRegression(max_iter=200)  # keep max_iter high enough for convergence
logmodel.fit(X_train, y_train)

# Predictions
predictions = logmodel.predict(X_test)

# Evaluation
print("\nAccuracy:", accuracy_score(y_test, predictions))
cm = confusion_matrix(y_test, predictions)
print("\nConfusion matrix:\n", cm)
print("\nClassification report:\n", classification_report(y_test, predictions))

# Confusion matrix heatmap for visualization
sns.heatmap(cm, annot=True, fmt='d')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# Example prediction (avoid warning by using DataFrame with same columns)
# Make sure columns are in the same order as X.columns
print("\nModel feature columns:", list(X.columns))

example_passenger_df = pd.DataFrame(
    [[3, 25, 0, 0, 10, 1, 0, 1]],
    columns=X.columns               # this ensures correct feature names & order
)

print("\nExample passenger:\n", example_passenger_df)
print("Prediction (0=Not survived,1=Survived):", logmodel.predict(example_passenger_df))
print("Prediction probabilities (prob of [not survive, survive]):", logmodel.predict_proba(example_passenger_df))
