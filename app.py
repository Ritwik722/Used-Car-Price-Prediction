from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "used_car_model.pkl"
DATA_PATH = BASE_DIR / "data" / "used_cars.csv"

app = Flask(__name__)
model_bundle = None
startup_error = None


def load_or_train():
    """Load the saved .pkl model, or train it automatically on first launch."""
    global model_bundle

    if MODEL_PATH.exists():
        try:
            model_bundle = joblib.load(MODEL_PATH)
            return
        except Exception:
            # Rebuild automatically if the bundled pickle is incompatible/corrupt.
            MODEL_PATH.unlink(missing_ok=True)

    # No separate `python train_model.py` command is required.
    from train_model import train_and_save
    model_bundle = train_and_save(DATA_PATH, MODEL_PATH)


try:
    load_or_train()
except Exception as exc:
    # Keep the UI/API online so the user sees a clear dataset/setup message.
    startup_error = str(exc)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    ready = model_bundle is not None
    return jsonify({
        "status": "ready" if ready else "setup_required",
        "model_info": model_bundle.get("metrics") if ready else None,
        "message": "Model loaded successfully." if ready else startup_error
    }), 200 if ready else 503


@app.post("/api/predict")
def predict():
    if model_bundle is None:
        return jsonify({
            "error": "The prediction model is not ready.",
            "details": startup_error or "Add the required dataset and restart the application."
        }), 503

    payload = request.get_json(silent=True) or request.form
    try:
        model_year = float(payload.get("model_year"))
        milage = float(payload.get("milage"))
        accident = str(payload.get("accident", "")).strip()

        if not 1880 <= model_year <= 2100:
            raise ValueError("Model year must be between 1880 and 2100.")
        if milage < 0:
            raise ValueError("Mileage cannot be negative.")
        if not accident:
            raise ValueError("Please enter the accident history category.")

        features = pd.DataFrame([{
            "model_year": model_year,
            "milage": milage,
            "accident": accident
        }], columns=["model_year", "milage", "accident"])

        predicted_price = float(model_bundle["model"].predict(features)[0])
        return jsonify({
            "predicted_price": round(predicted_price, 2),
            "currency": "same currency/unit as the training price column",
            "model_info": model_bundle.get("metrics", {})
        })
    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc) or "Please enter valid values."}), 400
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Prediction failed. Check the Flask server logs."}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
