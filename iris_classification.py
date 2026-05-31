import pandas as pd
import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

def train_and_evaluate(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"{name} Accuracy: {accuracy * 100:.2f}%")
    return model, accuracy

def main():
    # 1. Load dataset
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = iris.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 2. Add a "comparison" feature
    print("--- Model Comparison ---")
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM": SVC(kernel='linear', random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5)
    }
    
    best_model = None
    best_accuracy = 0
    
    for name, model in models.items():
        trained_model, accuracy = train_and_evaluate(name, model, X_train, X_test, y_train, y_test)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = trained_model

    # Save the best model for the prediction script
    joblib.dump(best_model, 'best_iris_model.pkl')
    print(f"\nSaved the best model ({best_model.__class__.__name__}) to 'best_iris_model.pkl'")

    # 3. Allow manual measurements through the terminal
    print("\n--- Manual Input Mode ---")
    while True:
        try:
            choice = input("Would you like to test a manual measurement? (y/n): ").lower()
            if choice != 'y':
                break
            
            sl = float(input("Enter Sepal Length: "))
            sw = float(input("Enter Sepal Width: "))
            pl = float(input("Enter Petal Length: "))
            pw = float(input("Enter Petal Width: "))
            
            prediction = best_model.predict([[sl, sw, pl, pw]])
            print(f"Predicted Species: {iris.target_names[prediction][0]}")
        except ValueError:
            print("Invalid input. Please enter numbers.")

if __name__ == "__main__":
    main()
