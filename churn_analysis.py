# Customer Churn Analysis Project

# Importing libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Loading dataset
df = pd.read_csv(
    r"C:\Users\ADMIN\OneDrive\Desktop\AI-Internship\AI-INTERN\churn.csv"
)

# Display first 5 rows
print("\nFIRST 5 ROWS OF DATASET:\n")
print(df.head())

# Dataset information
print("\nDATASET INFORMATION:\n")
print(df.info())

# Missing values
print("\nMISSING VALUES:\n")
print(df.isnull().sum())

# Remove customerID column
df.drop("customerID", axis=1, inplace=True)

# Convert TotalCharges column to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Fill missing values
df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].median()
)

# Convert categorical text columns into numeric values
categorical_columns = df.select_dtypes(include=['object']).columns

label_encoder = LabelEncoder()

for column in categorical_columns:
    df[column] = label_encoder.fit_transform(df[column])

# Split features and target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create Logistic Regression model
model = LogisticRegression(max_iter=1000)

# Train model
model.fit(X_train, y_train)

# Predict results
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL ACCURACY:\n")
print(f"{accuracy * 100:.2f}%")

# Classification report
print("\nCLASSIFICATION REPORT:\n")
print(classification_report(y_test, y_pred))

# Visualization
plt.figure(figsize=(6, 4))

df["Churn"].value_counts().plot(kind="bar")

plt.title("Customer Churn Count")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")

# Show graph
plt.show()

# End of project