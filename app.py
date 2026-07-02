
from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import cv2
import os
import base64

app = Flask(__name__)

# allow larger images
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

model = tf.keras.models.load_model("violence_model.h5")
IMG_SIZE = 224

def predict_image(path):

    img = cv2.imread(path)

    img = cv2.resize(img,(224,224))

    img = tf.keras.applications.efficientnet.preprocess_input(img)

    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)

    prediction_value = prediction[0][0]

    if prediction_value > 0.5:
        label = "Violence"
    else:
        label = "Non Violence"

    confidence = prediction_value * 100

    return label, confidence

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/upload_page')
def upload_page():
    return render_template("upload.html")

@app.route('/predict', methods=['POST'])
def predict():

    # OPTION 1 : Upload image
    file = request.files.get('image')

    if file and file.filename != "":
        path = os.path.join("uploads", file.filename)
        file.save(path)
        label, confidence = predict_image(path)

    # OPTION 2 : Camera captured image
    else:

        img_data = request.form.get('captured_image')

        if img_data is None:
            return "No image received"

        img_data = img_data.split(",")[1]

        img_bytes = base64.b64decode(img_data)

        np_arr = np.frombuffer(img_bytes, np.uint8)

        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        temp_path = "uploads/captured.png"

        cv2.imwrite(temp_path, img)

        label, confidence = predict_image(temp_path)

    return render_template(
        "result.html",
        label=label,
        confidence=round(confidence,2)
    )

if __name__ == "__main__":
    app.run(debug=True)
