from flask import Flask, render_template, request
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Load the model once when the app starts
model_path = os.path.join('model', 'titanic_survival_model.pkl')
model = joblib.load(model_path)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # 1. Get data from form
        pclass = int(request.form['pclass'])
        sex = request.form['sex']
        age = float(request.form['age'])
        fare = float(request.form['fare'])
        embarked = request.form['embarked']

        # 2. Create DataFrame (Must match the column names used in training)
        input_data = pd.DataFrame({
            'Pclass': [pclass],
            'Sex': [sex],
            'Age': [age],
            'Fare': [fare],
            'Embarked': [embarked]
        })

        # 3. Make Prediction
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1] # Probability of survival

        # 4. Return result
        if prediction == 1:
            result_text = "Survived"
            result_class = "safe"
            prob_percent = round(probability * 100, 2)
        else:
            result_text = "Did Not Survive"
            result_class = "danger"
            prob_percent = round((1 - probability) * 100, 2)

        return render_template('index.html', 
                               prediction_text=f"Prediction: {result_text}",
                               confidence_text=f"Confidence: {prob_percent}%",
                               result_class=result_class)

if __name__ == '__main__':
    app.run(debug=True)