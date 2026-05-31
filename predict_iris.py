import joblib
from sklearn.datasets import load_iris
import sys

def predict():
    # Load the saved model
    try:
        model = joblib.load('best_iris_model.pkl')
        iris = load_iris()
    except FileNotFoundError:
        print("Error: Model file 'best_iris_model.pkl' not found. Run iris_classification.py first.")
        return

    print("--- Iris Species Predictor ---")
    
    # Check if arguments were passed via CLI, else ask for input
    if len(sys.argv) == 5:
        try:
            features = [float(x) for x in sys.argv[1:]]
        except ValueError:
            print("Error: All 4 arguments must be numbers.")
            return
    else:
        try:
            print("Please enter the following measurements:")
            sl = float(input("Sepal Length: "))
            sw = float(input("Sepal Width: "))
            pl = float(input("Petal Length: "))
            pw = float(input("Petal Width: "))
            features = [sl, sw, pl, pw]
        except ValueError:
            print("Error: Invalid input. Please enter numbers.")
            return

    prediction = model.predict([features])
    species = iris.target_names[prediction][0]
    print(f"\nResult: The flower is likely a {species.upper()}")

if __name__ == "__main__":
    predict()
