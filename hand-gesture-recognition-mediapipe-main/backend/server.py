import sys
import os
from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np

# fix root path
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from backend.ml_engine import predict_gesture

app = Flask(__name__)
CORS(app)  # IMPORTANT FIX

@app.route("/predict", methods=["POST"])
def predict():
    try:
        file = request.files.get("frame")

        if file is None:
            return jsonify({"error": "No frame received"}), 400

        npimg = np.frombuffer(file.read(), np.uint8)
        frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"error": "Invalid image"}), 400

        result = predict_gesture(frame)
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000, threaded=True)