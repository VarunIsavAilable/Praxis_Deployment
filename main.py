from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
from keras.preprocessing.image import img_to_array
import numpy as np
import io
from PIL import Image

app = Flask(__name__)

# load the trained model
model = load_model("model.h5")

IMAGE_SIZE = 128
class_labels = ['pituitary', 'glioma', 'notumor', 'meningioma']


@app.route("/", methods=["GET"])
def home():
    return "Brain Tumor Detection API is running!"


@app.route("/predict", methods=["POST"])
def predict():

    # check if image is sent in request
    if "image" not in request.files:
        return jsonify({"error": "Please send an image file with key 'image'"}), 400

    file = request.files["image"]

    # read and preprocess the image
    img = Image.open(io.BytesIO(file.read())).convert("RGB")
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE))
    img_array = np.array(img) / 255.0          # normalize pixel values
    img_array = np.expand_dims(img_array, axis=0)  # model expects shape (1, 128, 128, 3)

    # make prediction
    predictions = model.predict(img_array)
    predicted_index = int(np.argmax(predictions))
    confidence = float(np.max(predictions))
    label = class_labels[predicted_index]

    # check if tumor or not
    if label == "notumor":
        result = "No Tumor Detected"
    else:
        result = f"Tumor Detected: {label.capitalize()}"

    return jsonify({
        "result": result,
        "confidence": f"{round(confidence * 100, 2)}%"
    })


if __name__ == "__main__":
    app.run(debug=True)
