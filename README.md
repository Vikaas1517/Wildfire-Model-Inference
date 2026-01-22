🔥 Wildfire Model Inference
📌 Overview

This repository focuses on wildfire detection using deep learning inference. A trained Convolutional Neural Network (CNN) model is used to predict whether an input image contains wildfire (Fire) or No Fire.
The system supports inference on new, unseen images, enabling real-world wildfire monitoring and early warning applications.

🎯 Objectives

Perform accurate wildfire detection from images

Enable real-time or batch image inference

Reduce false alarms through robust deep learning models

Support disaster management and environmental monitoring

🧠 Model Architecture

CNN-based architecture (ResNet-based model)

Pre-trained weights with transfer learning

Fine-tuned for wildfire classification

Binary classification:

🔥 Fire

🌲 No Fire

📂 Project Structure
Wildfire-Model-Inference/
│
├── model/
│   └── wildfire_model.h5
│
├── data/
│   └── sample_images/
│
├── src/
│   ├── inference.py
│   └── preprocessing.py
│
├── results/
│   └── predictions.csv
│
├── requirements.txt
└── README.md

🛠️ Technologies Used

Python

TensorFlow / Keras

NumPy

OpenCV / PIL

Matplotlib (for visualisation)

⚙️ Installation
git clone https://github.com/your-username/Wildfire-Model-Inference.git
cd Wildfire-Model-Inference
pip install -r requirements.txt

▶️ Usage
Run Inference on Images
python src/inference.py --image path/to/image.jpg

Output

Predicted class: Fire / No Fire

Confidence score

Optional visual overlay for prediction

📊 Sample Output
Prediction: Fire
Confidence: 94.6%

🚀 Applications

Forest fire early warning systems

Disaster management & response

Environmental monitoring

Smart surveillance systems

AI-powered safety solutions

📌 Future Enhancements

Real-time video stream inference

Smoke detection integration

Geospatial mapping of fire-prone areas

Deployment using Flask / FastAPI

Mobile & edge-device optimisation

🤝 Contributing

Contributions are welcome!
Feel free to fork the repository and submit pull requests.
