from flask import Flask, render_template, request
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.inception_v3 import preprocess_input
import numpy as np
import os

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploaded_images'

# Load your trained InceptionV3 model
model = load_model("inception_forestfire.h5")

# Prediction function
def predict_fire(img_path):
    # Load and preprocess image for InceptionV3
    img = image.load_img(img_path, target_size=(299, 299))  # Inception size
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)  # Apply Inception preprocessing

    prediction = model.predict(img_array)[0][0]  # Assuming binary classification
    return " No Fire has been detected" if prediction > 0.5 else " Fire Detected"

# Home route
@app.route('/')
def home():
    return render_template('index.html')

# Upload & predict route
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "No file uploaded", 400

    file = request.files['file']
    if file.filename == '':
        return "No file selected", 400

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    result = predict_fire(filepath)
    return render_template('index.html', prediction=result, image_path=filepath)

if __name__ == "__main__":
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    app.run(debug=True)
