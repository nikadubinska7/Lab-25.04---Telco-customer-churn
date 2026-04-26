# churn_prediction.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.metrics import confusion_matrix, classification_report


# ==============================
# Step 1: Load and Explore Data
# ==============================

# Load the dataset
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("=" * 50)
print("DATASET LOADED")
print("=" * 50)

print("Dataset shape:")
print(df.shape)

print("\nFirst 5 rows:")
print(df.head())

#Explore columns and data types
print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nDataset info:")
print(df.info())

# Check for missing values
print("\nMissing values per column:")
print(df.isnull().sum())

print("\nDataset info:")
print(df.info())

#Check target distribution
print("\nTarget distribution - Churn:")
print(df["Churn"].value_counts())

print("\nTarget distribution percentage:")
print(df["Churn"].value_counts(normalize=True) * 100)

#Summary statistics
print("\nSummary statistics for numeric columns:")
print(df.describe())

# Visualize the target variable
# Churn count plot
df["Churn"].value_counts().plot(kind="bar")

plt.title("Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

#Visualize key features
plt.figure(figsize=(6, 4))
plt.title("Tenure Distribution by Churn")
plt.xlabel("Tenure")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.show()

# Churn by contract type
contract_churn = pd.crosstab(df["Contract"], df["Churn"])

contract_churn.plot(kind="bar")

plt.title("Churn by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Tenure distribution
df["tenure"].plot(kind="hist", bins=30)

plt.title("Distribution of Customer Tenure")
plt.xlabel("Tenure in Months")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.show()

#In Step 1, I loaded the Telco Customer Churn dataset using pandas. 
#I explored the dataset shape, column names, data types, missing values, and summary statistics. 
# I also checked the distribution of the target variable, Churn, to understand how many customers left the company compared to those who stayed. 
# Finally, I created basic visualizations to inspect churn distribution, churn by contract type, and customer tenure distribution.

#The dataset contains 7,043 customers and 21 columns. 
# The target variable is Churn, with 5,174 customers who did not churn and 1,869 customers who churned. 
# This means approximately 73.46% of customers stayed, while 26.54% churned. 
# The dataset is imbalanced, so evaluation metrics such as precision and recall will be important in addition to accuracy. 
# Most categorical variables are stored as object types, and TotalCharges also appears as object even though it should be numeric. 
# This will need to be cleaned during preprocessing.


# ==================================================
# STEP 2: DATA PREPROCESSING
# ==================================================

print("\n" + "=" * 50)
print("STEP 2: DATA PREPROCESSING")
print("=" * 50)

# Convert TotalCharges from object to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

print("\nMissing values after converting TotalCharges:")
print(df.isnull().sum())

# Fill missing TotalCharges values with the median
total_charges_median = df["TotalCharges"].median()
df["TotalCharges"] = df["TotalCharges"].fillna(total_charges_median)

print("\nMissing values after filling TotalCharges:")
print(df.isnull().sum())

# Drop customerID because it is not useful for prediction
df = df.drop("customerID", axis=1)

# Convert target variable to binary
df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

print("\nTarget variable after conversion:")
print(df["Churn"].value_counts())

# Convert categorical variables into dummy variables
df_encoded = pd.get_dummies(df, drop_first=True)

print("\nShape after encoding:")
print(df_encoded.shape)

print("\nFirst 5 rows after preprocessing:")
print(df_encoded.head())

print("\nData types after preprocessing:")
print(df_encoded.dtypes)

# Separate features and target
X = df_encoded.drop("Churn", axis=1)
y = df_encoded["Churn"]

print("\nFeature matrix shape:")
print(X.shape)

print("\nTarget vector shape:")
print(y.shape)

#In Step 2, I cleaned and prepared the dataset for modeling. 
# The TotalCharges column was converted from object type to numeric because it represents a monetary value. 
# Any invalid or blank values created during conversion were filled with the median TotalCharges value. 
# I removed customerID because it is only an identifier and does not help predict churn. 
# The Churn target variable was converted from Yes/No into binary values, where Yes equals 1 and No equals 0. 
# Finally, categorical variables were converted into numeric dummy variables using one-hot encoding, and the dataset was split into features X and target y.


# ==================================================
# STEP 3: SPLIT THE DATA
# ==================================================

print("\n" + "=" * 50)
print("STEP 3: SPLIT THE DATA")
print("=" * 50)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

#Check the split sizes
print("\nTraining feature shape:")
print(X_train.shape)

print("\nTesting feature shape:")
print(X_test.shape)

print("\nTraining target shape:")
print(y_train.shape)

print("\nTesting target shape:")
print(y_test.shape)

# Check churn distribution in train and test sets
print("\nChurn distribution in training set:")
print(y_train.value_counts(normalize=True) * 100)

print("\nChurn distribution in testing set:")
print(y_test.value_counts(normalize=True) * 100)


#In Step 3, I split the preprocessed dataset into training and testing sets. 
# I used an 80/20 split, where 80% of the data was used to train the model and 20% was reserved for testing. 
# I set random_state=42 to make the results reproducible. 
# I also used stratify=y to preserve the original churn distribution in both the training and testing sets, 
# which is important because the dataset is imbalanced.


# ==================================================
# STEP 4: TRAIN A KNN MODEL
# ==================================================

print("\n" + "=" * 50)
print("STEP 4: TRAIN A KNN MODEL")
print("=" * 50)

# Create KNN classifier with 5 neighbors
knn = KNeighborsClassifier(n_neighbors=5)

# Train the model
knn.fit(X_train, y_train)

print("\nKNN model trained successfully with n_neighbors=5.")


#In Step 4, I created a K-Nearest Neighbors classifier using sklearn. 
# I started with n_neighbors=5, as required by the lab instructions. 
# The model was trained using the training feature set X_train and training target values y_train. 
# KNN predicts a customer's churn status by comparing that customer to the most similar customers in the training data.

# ==================================================
# STEP 5: MAKE PREDICTIONS AND EVALUATE
# ==================================================

print("\n" + "=" * 50)
print("STEP 5: MAKE PREDICTIONS AND EVALUATE")
print("=" * 50)

# Make predictions on the test set
y_pred = knn.predict(X_test)

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

print("\nModel performance with K=5:")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion matrix:")
print(cm)

# Visualize confusion matrix
plt.imshow(cm)
plt.title("Confusion Matrix - KNN K=5")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks([0, 1], ["No Churn", "Churn"])
plt.yticks([0, 1], ["No Churn", "Churn"])

# Add numbers inside the matrix
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.colorbar()
plt.tight_layout()
plt.show()

# Classification report
print("\nClassification report:")
print(classification_report(y_test, y_pred))

#In Step 5, I used the trained KNN model to make predictions on the test set. 
#I evaluated the model using accuracy, precision, recall, a confusion matrix, and a classification report. 
#The KNN model achieved 76.58% accuracy, meaning it correctly predicted most customers overall. 
#However, the recall is low at 43.05%, so the model missed many actual churners, making it only moderately useful for churn detection.

# ==================================================
# STEP 6: EXPERIMENT AND IMPROVE
# ==================================================

print("\n" + "=" * 50)
print("STEP 6: EXPERIMENT AND IMPROVE")
print("=" * 50)

# K values to test
k_values = [1, 3, 5, 7, 9, 11, 15]

# Store results
results = []

for k in k_values:
    # Create model
    model = KNeighborsClassifier(n_neighbors=k)

    # Train model
    model.fit(X_train, y_train)

    # Make predictions
    y_pred_k = model.predict(X_test)

    # Calculate metrics
    acc = accuracy_score(y_test, y_pred_k)
    prec = precision_score(y_test, y_pred_k)
    rec = recall_score(y_test, y_pred_k)

    # Save results
    results.append({
        "K": k,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec
    })

# Convert results to DataFrame
results_df = pd.DataFrame(results)

print("\nKNN performance comparison:")
print(results_df)

# Choose best K based on recall
best_k_row = results_df.loc[results_df["Recall"].idxmax()]

print("\nBest K based on recall:")
print(best_k_row)

# Plot accuracy, precision, and recall for each K
plt.plot(results_df["K"], results_df["Accuracy"], marker="o", label="Accuracy")
plt.plot(results_df["K"], results_df["Precision"], marker="o", label="Precision")
plt.plot(results_df["K"], results_df["Recall"], marker="o", label="Recall")

plt.title("KNN Performance for Different K Values")
plt.xlabel("K Value")
plt.ylabel("Score")
plt.xticks(k_values)
plt.legend()
plt.tight_layout()
plt.show()

#In Step 6, I tested K values of 1, 3, 5, 7, 9, 11, and 15. 
#Accuracy increased slightly, from 76.58% at K=5 to 78.85% at K=9 and K=15. 
#However, recall stayed low across all K values, with the best recall only 45.45% at K=1. 
#Overall, changing K did not significantly improve the model, especially because it still missed many actual churn customers.

# ==================================================
# STEP 7: ANALYSIS AND RECOMMENDATIONS
# ==================================================

print("\n" + "=" * 50)
print("STEP 7: ANALYSIS AND RECOMMENDATIONS")
print("=" * 50)

# Churn rate by contract type
contract_churn_rate = df.groupby("Contract")["Churn"].mean() * 100

print("\nChurn rate by contract type:")
print(contract_churn_rate)

contract_churn_rate.plot(kind="bar")

plt.title("Churn Rate by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Churn rate by internet service
internet_churn_rate = df.groupby("InternetService")["Churn"].mean() * 100

print("\nChurn rate by internet service:")
print(internet_churn_rate)

internet_churn_rate.plot(kind="bar")

plt.title("Churn Rate by Internet Service")
plt.xlabel("Internet Service")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Average tenure by churn
tenure_by_churn = df.groupby("Churn")["tenure"].mean()

print("\nAverage tenure by churn:")
print(tenure_by_churn)

tenure_by_churn.plot(kind="bar")

plt.title("Average Tenure by Churn")
plt.xlabel("Churn")
plt.ylabel("Average Tenure")
plt.xticks([0, 1], ["No Churn", "Churn"], rotation=0)
plt.tight_layout()
plt.show()

# Average monthly charges by churn
charges_by_churn = df.groupby("Churn")["MonthlyCharges"].mean()

print("\nAverage monthly charges by churn:")
print(charges_by_churn)

charges_by_churn.plot(kind="bar")

plt.title("Average Monthly Charges by Churn")
plt.xlabel("Churn")
plt.ylabel("Average Monthly Charges")
plt.xticks([0, 1], ["No Churn", "Churn"], rotation=0)
plt.tight_layout()
plt.show()