# Credit Card Fraud Detection using Random Forest

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

def main():
    try:
        # Load dataset (Make sure creditcard.csv is in same folder)
        data = pd.read_csv("creditcard.csv")
        print("Dataset loaded successfully!\n")

        # Features and target
        X = data.drop("Class", axis=1)
        y = data["Class"]

        # Scale 'Amount' and 'Time'
        scaler = StandardScaler()
        X[["Amount", "Time"]] = scaler.fit_transform(X[["Amount", "Time"]])

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        # Create model
        model = RandomForestClassifier(n_estimators=100, random_state=42)

        # Train model
        model.fit(X_train, y_train)

        # Predictions
        y_pred = model.predict(X_test)

        # Evaluation
        print("Model Results:\n")
        print("Accuracy:", accuracy_score(y_test, y_pred))
        print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
        print("\nClassification Report:\n", classification_report(y_test, y_pred))

    except FileNotFoundError:
        print("Error: 'creditcard.csv' file not found.")
        print("Please place the dataset in the same folder as this Python file.")

if __name__ == "__main__":
    main()
    data = pd.read_csv("creditcard(2).csv")