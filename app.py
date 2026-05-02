from pathlib import Path
from flask import Flask, request, render_template
import torch
import torch.nn as nn
import numpy as np
import pickle
import csv

app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent

# =========================
# load artifacts
# =========================
def load_columns():
    columns_path = BASE_DIR / "encoder_columns.pkl"
    if columns_path.exists():
        with columns_path.open("rb") as file:
            return list(pickle.load(file))

    dataset_path = BASE_DIR / "toy-dataset" / "toy_dataset.csv"
    with dataset_path.open(newline="") as file:
        rows = list(csv.DictReader(file))

    cities = sorted({row["City"] for row in rows})
    genders = sorted({row["Gender"] for row in rows})
    return (
        ["Age", "Income"]
        + [f"City_{city}" for city in cities]
        + [f"Gender_{gender}" for gender in genders]
    )


def encode_row(city, gender, age, income, columns):
    values = np.zeros(len(columns), dtype=np.float32)
    column_index = {column: index for index, column in enumerate(columns)}

    values[column_index["Age"]] = age
    values[column_index["Income"]] = income

    city_column = f"City_{city}"
    gender_column = f"Gender_{gender}"

    if city_column not in column_index:
        raise ValueError(f"Unsupported city: {city}")
    if gender_column not in column_index:
        raise ValueError(f"Unsupported gender: {gender}")

    values[column_index[city_column]] = 1
    values[column_index[gender_column]] = 1
    return values


def load_scaler(columns):
    scaler_path = BASE_DIR / "scaler.pkl"
    if scaler_path.exists():
        with scaler_path.open("rb") as file:
            return pickle.load(file)

    dataset_path = BASE_DIR / "toy-dataset" / "toy_dataset.csv"
    with dataset_path.open(newline="") as file:
        rows = list(csv.DictReader(file))

    encoded_rows = [
        encode_row(
            row["City"],
            row["Gender"],
            float(row["Age"]),
            float(row["Income"]),
            columns,
        )
        for row in rows
    ]
    data = np.vstack(encoded_rows)
    mean = data.mean(axis=0)
    scale = data.std(axis=0)
    scale[scale == 0] = 1
    return mean, scale


def transform(values, scaler):
    if hasattr(scaler, "transform"):
        return scaler.transform([values])

    mean, scale = scaler
    return np.array([(values - mean) / scale], dtype=np.float32)


columns = load_columns()
scaler = load_scaler(columns)

# =========================
# model
# =========================
class Model(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.model(x)

checkpoint = torch.load(BASE_DIR / "model.pth", map_location="cpu")
state_dict = checkpoint.get("model_state", checkpoint)
input_dim = state_dict["model.0.weight"].shape[1]

if input_dim != len(columns):
    raise ValueError(f"Model expects {input_dim} inputs, but preprocessing created {len(columns)}")

model = Model(input_dim)
model.load_state_dict(state_dict)
model.eval()

# =========================
# home
# =========================
@app.route('/')
def home():
    return render_template("index.html")

# =========================
# predict
# =========================
@app.route('/predict', methods=['POST'])
def predict():

    try:
        city = request.form['city']
        gender = request.form['gender']
        age = float(request.form['age'])
        income = float(request.form['income'])

        x = encode_row(city, gender, age, income, columns)
        x = transform(x, scaler)
        x = torch.tensor(x, dtype=torch.float32)

        with torch.no_grad():
            out = model(x)
            prob = torch.sigmoid(out)
            pred = (prob > 0.5).item()

        result = "Yes" if pred == 1 else "No"

        return render_template("index.html", prediction_text=result)

    except Exception as e:
        return render_template("index.html", prediction_text=str(e))


if __name__ == "__main__":
    app.run(debug=True, port=5001)
