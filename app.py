from flask import Flask, render_template, request, jsonify
import pickle, os, json
from ml_model import HealthPredictor

app = Flask(__name__)
predictor = HealthPredictor()

# Train on startup if no saved model
MODEL_PATH = "models/health_model.pkl"
if os.path.exists(MODEL_PATH):
    predictor.load(MODEL_PATH)
else:
    predictor.train()
    predictor.save(MODEL_PATH)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    result = predictor.predict(data)
    return jsonify(result)

@app.route("/model_info")
def model_info():
    return jsonify(predictor.get_model_info())

if __name__ == "__main__":
    app.run(debug=True, port=5000)
