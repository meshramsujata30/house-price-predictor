from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)
model = pickle.load(open('banglore_home_prices_model.pickle','rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    total_sqft = float(request.form['total_sqft'])
    bath = int(request.form['bath'])
    bhk = int(request.form['bhk'])
    input_data = np.array([[total_sqft, bath, bhk]])
    prediction = model.predict(input_data)[0]
    return render_template('index.html', prediction_text=f'Estimated Price: {prediction:.2f} Lakhs')

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=8080)