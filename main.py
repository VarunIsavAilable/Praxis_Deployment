from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
from keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os
import io
from PIL import Image

app = Flask(__name__)


MODEL_PATH = os.environ.get("MODEL_PATH", "model.h5")
model = load_model(MODEL_PATH)
print("Model loaded successfully!")


IMAGE_SIZE = 128
CLASS_LABELS = ['pituitary', 'glioma', 'notumor', 'meningioma']



def preprocess_image(image_bytes):
    
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

   
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE))

    
    img_array = np.array(img)

   
    img_array = img_array / 255.0

    
    img_array = np.expand_dims(img_array, axis=0)

    return img_array



def predict_tumor(img_array):
   
    predictions = model.predict(img_array)

    
    predicted_index = int(np.argmax(predictions))

    
    confidence = float(np.max(predictions))

  
    label = CLASS_LABELS[predicted_index]

    
    all_probs = {
        CLASS_LABELS[i]: round(float(predictions[0][i]) * 100, 2)
        for i in range(len(CLASS_LABELS))
    }

    return label, confidence, all_probs


# -------------------------------------------------------
# Home route - just to check if the server is running
# You can open this in browser after deploying on render
# -------------------------------------------------------
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "running",
        "message": "Brain Tumor Detection API is working!",
        "how_to_use": "Send a POST request to /predict with an image file"
    })


# -------------------------------------------------------
# This is the main prediction route
# It accepts a POST request with an image file
# and returns the tumor type and confidence score
# -------------------------------------------------------
@app.route("/predict", methods=["POST"])
def predict():

    # check if the request has an image file
    if "image" not in request.files:
        return jsonify({
            "error": "No image found in request",
            "hint": "Make sure you are sending the image with key name 'image'"
        }), 400

    file = request.files["image"]

    # check if user actually selected a file
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    # only allow image file types
    allowed_extensions = {"jpg", "jpeg", "png", "bmp", "webp"}
    ext = file.filename.rsplit(".", 1)[-1].lower()
    if ext not in allowed_extensions:
        return jsonify({
            "error": f"File type '{ext}' is not supported",
            "supported_types": list(allowed_extensions)
        }), 400

    try:
        # read the image bytes from the request
        image_bytes = file.read()

        # preprocess the image - resize, normalize, add batch dimension
        img_array = preprocess_image(image_bytes)

        # run the model and get the prediction
        label, confidence, all_probs = predict_tumor(img_array)

        # prepare the result message based on predicted label
        if label == "notumor":
            result = "No Tumor Detected"
        else:
            result = f"Tumor Detected: {label.capitalize()}"

        # return the final response as JSON
        return jsonify({
            "result": result,
            "predicted_class": label,
            "confidence": f"{round(confidence * 100, 2)}%",
            "all_class_probabilities": all_probs
        }), 200

    except Exception as e:
        # if anything goes wrong, return the error message
        return jsonify({
            "error": "Something went wrong during prediction",
            "details": str(e)
        }), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
