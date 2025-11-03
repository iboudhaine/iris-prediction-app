from flask import Flask, render_template, request
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

app = Flask(__name__)

iris = load_iris()
X = iris.data
y = iris.target
model = DecisionTreeClassifier()
model.fit(X, y)

@app.route('/')
def home():
    """Renders the home page with the input form."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Receives the input from the form and predicts the Iris species."""
    if request.method == 'POST':
        sepal_length = float(request.form['sepal_length'])
        sepal_width = float(request.form['sepal_width'])
        petal_length = float(request.form['petal_length'])
        petal_width = float(request.form['petal_width'])

        features = [[sepal_length, sepal_width, petal_length, petal_width]]

        prediction_index = model.predict(features)[0]
        predicted_species = iris.target_names[prediction_index]

        return render_template('index.html', prediction_text=f'Predicted Species: {predicted_species.capitalize()}')

if __name__ == '__main__':
    app.run(debug=True)
    