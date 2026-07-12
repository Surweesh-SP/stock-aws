from flask import Blueprint
from flask import jsonify
from flask import request

from predictor import predict_stock
from utils import prepare_features

routes = Blueprint("routes", __name__)


@routes.route("/", methods=["GET"])
def home():

    return jsonify({
        "application": "AI Stock Trading API",
        "status": "Running"
    })


@routes.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "Healthy"
    })


@routes.route("/model-info", methods=["GET"])
def model_info():

    return jsonify({
        "Model": "Random Forest",
        "Version": "1.0",
        "Task": "BUY / SELL Classification"
    })


@routes.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    features = prepare_features(data)

    result = predict_stock(features)

    return jsonify(result)