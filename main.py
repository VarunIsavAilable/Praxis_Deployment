from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
from keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os
import io
from PIL import Image

app = Flask(__name__)

# -------------------------------------------------------
# Load the trained model when the server starts
# We trained this model using VGG16 with transfer learning
# The model is saved as model.h5 in the same directory
# -------------------------------------------------------
MODEL_PATH = os.environ.get("MODEL_PATH", "model.h5")
model = load_model(MODEL_PATH)
print("Model loaded successfully!")

# -------------------------------------------------------
# These are the 4 classes our model was trained on
# The order matters - it should match how we trained it
# -------------------------------------------------------
IMAGE_SIZE = 128
CLASS_LABELS = ['pituitary', 'glioma', 'notumor', 'meningioma']


# -------------------------------------------------------
# This function takes the raw image bytes sent by the user
# and preprocesses it the same way we did during training
# -------------------------------------------------------
def preprocess_image(image_bytes):
    # open the image from bytes and convert to RGB
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # resize image to 128x128 because that's what our model expects
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE))

    # convert image to numpy array
    img_array = np.array(img)

    # normalize pixel values from 0-255 to 0-1
    # we did the same thing during training in augment_image()
    img_array = img_array / 255.0

    # model expects input shape of (batch_size, 128, 128, 3)
    # so we add an extra dimension at the front
    img_array = np.expand_dims(img_array, axis=0)

    return img_array


# -------------------------------------------------------
# This function takes the preprocessed image array
# runs it through the model and returns the prediction
# -------------------------------------------------------
def predict_tumor(img_array):
    # get predictions from the model
    # predictions is an array of probabilities for each class
    predictions = model.predict(img_array)

    # get the index of the class with highest probability
    predicted_index = int(np.argmax(predictions))

    # get the confidence score of the predicted class
    confidence = float(np.max(predictions))

    # get the class label using the predicted index
    label = CLASS_LABELS[predicted_index]

    # get probabilities for all classes (useful for debugging)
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


# -------------------------------------------------------
# Run the flask app
# host 0.0.0.0 makes it accessible from outside (needed for render)
# PORT is set by render automatically as an environment variable
# -------------------------------------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
