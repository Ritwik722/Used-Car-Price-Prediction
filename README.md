# Used Car Price Prediction

An end-to-end machine learning application that estimates a used car's market price from its model year, mileage, and accident history. The project includes a Flask web interface, REST API, scikit-learn training pipeline, serialized model, analysis notebook, and exploratory visualizations.

## Features

- Estimates prices through a responsive Flask web interface
- Automatically trains and saves a model when the bundle is missing or incompatible
- Compares five regression algorithms and selects the model with the lowest test MAE
- Handles formatted numeric values such as `51,000 mi.` and `$10,300`
- Provides `/api/health` and `/api/predict` endpoints
- Includes a model comparison notebook and visualization assets

## Model Performance

The bundled model was rebuilt from `data/used_cars.csv` using an 80/20 random train/test split with `random_state=42`.

| Metric | Value |
|---|---:|
| Selected model | Gradient Boosting |
| Test MAE | 28,001.42 |
| Test R-squared | 0.0649 |
| Training rows | 4,009 |

The project evaluates:

- Linear Regression
- Ridge Regression
- Random Forest
- Extra Trees
- Gradient Boosting

The trained bundle is stored at `models/used_car_model.pkl`.

## Visualizations

| Model comparison | Actual vs. predicted |
|---|---|
| ![Model comparison](images/model_comparison.png) | ![Actual vs. predicted](images/actual_vs_predicted.png) |

| Correlation heatmap | Outlier box plots |
|---|---|
| ![Correlation heatmap](images/correlation_heatmap.png) | ![Outlier box plots](images/boxplot_outliers.png) |

## Tech Stack

- Python 3
- Flask
- pandas
- NumPy
- scikit-learn
- Joblib
- HTML, CSS, and JavaScript
- Jupyter Notebook

## Getting Started

### Prerequisites

- Python 3.10 or newer
- `pip`

### Installation

Clone the repository and enter the project directory:

```bash
git clone https://github.com/Ritwik722/Used-Car-Price-Prediction.git
cd Used-Car-Price-Prediction
```

Create and activate a virtual environment:

**Linux/macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

### Run the Application

```bash
python app.py
```

Open <http://127.0.0.1:5000> in a browser.

At startup, Flask loads `models/used_car_model.pkl`. If the model is missing, corrupt, or incompatible, it rebuilds the bundle from `data/used_cars.csv`.

## Making a Prediction

Enter:

| Field | Example | Notes |
|---|---:|---|
| Model year | `2020` | Must be between 1880 and 2100 |
| Mileage | `45000` | Use the same unit used in the training dataset |
| Accident history | `None reported` | Prefer the exact category found in the CSV |

Example accident categories in the included dataset:

- `None reported`
- `At least 1 accident or damage reported`

## API

### Health Check

```http
GET /api/health
```

Successful response:

```json
{
  "status": "ready",
  "model_info": {
    "selected_model": "Gradient Boosting",
    "test_mae": 28001.423,
    "test_r2": 0.0649,
    "training_rows": 4009
  },
  "message": "Model loaded successfully."
}
```

### Predict Price

```http
POST /api/predict
Content-Type: application/json
```

```json
{
  "model_year": 2020,
  "milage": 45000,
  "accident": "None reported"
}
```

Example response:

```json
{
  "predicted_price": 32450.12,
  "currency": "same currency/unit as the training price column",
  "model_info": {
    "selected_model": "Gradient Boosting",
    "test_mae": 28001.423,
    "test_r2": 0.0649,
    "training_rows": 4009
  }
}
```

Example `curl` request:

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"model_year":2020,"milage":45000,"accident":"None reported"}'
```

## Retraining the Model

The normal retraining path runs automatically from `app.py`. To retrain explicitly in Python:

```python
from pathlib import Path
from train_model import train_and_save

train_and_save(
    Path("data/used_cars.csv"),
    Path("models/used_car_model.pkl"),
)
```

The training script requires these columns:

```text
model_year, milage, accident, price
```

Numeric values may include currency symbols and mileage suffixes. At least 10 valid rows and at least two distinct price values are required.

## Project Structure

```text
Used-Car-Price-Prediction/
├── app.py                         # Flask application and API routes
├── train_model.py                 # Cleaning, model comparison, and training
├── requirements.txt               # Python dependencies
├── data/
│   └── used_cars.csv              # Training dataset
├── models/
│   └── used_car_model.pkl         # Serialized trained model bundle
├── Notebooks/
│   └── Used_Car_Price_Prediction.ipynb
├── static/
│   ├── css/style.css
│   └── js/app.js
├── templates/
│   └── index.html
└── images/
    ├── actual_vs_predicted.png
    ├── boxplot_outliers.png
    ├── correlation_heatmap.png
    └── model_comparison.png
```

## Important Notes

- Predictions are estimates and may not reflect a vehicle's location, trim, condition, service history, or current market demand.
- The model uses only model year, mileage, and accident history.
- The API returns the training price column's original currency/unit, not an assumed currency.
- Keep accident-history categories consistent with the values in `data/used_cars.csv`.
- Joblib bundles should only be loaded from trusted sources.

## Notebook

For exploratory data analysis, preprocessing details, outlier analysis, feature relationships, and model experimentation, open:

```text
Notebooks/Used_Car_Price_Prediction.ipynb
```

## Contributing

1. Fork the repository.
2. Create a feature branch.
3. Make a focused change.
4. Run the app and verify `/api/health` and `/api/predict`.
5. Open a pull request.

## License

No license has been declared for this repository.
