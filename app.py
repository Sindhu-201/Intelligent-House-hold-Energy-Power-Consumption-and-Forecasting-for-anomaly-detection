from flask import Flask, render_template, request
import torch
import torch.nn as nn
import numpy as np
import joblib

app = Flask(__name__)

# ===============================
# Load Scaler and Threshold
# ===============================
scaler = joblib.load("scaler.pkl")
threshold = joblib.load("threshold.pkl")

# ===============================
# Positional Encoding (MUST MATCH TRAINING)
# ===============================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) *
                             (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

# ===============================
# Transformer Model (EXACT SAME AS TRAINING)
# ===============================
class TransformerModel(nn.Module):
    def __init__(self, input_dim=1, d_model=64, nhead=4, num_layers=3):
        super().__init__()

        self.embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.fc = nn.Linear(d_model, 1)

    def forward(self, x):
        x = self.embedding(x)
        x = self.pos_encoder(x)
        x = self.transformer(x)
        x = x[:, -1, :]
        return self.fc(x)

# ===============================
# Load Model
# ===============================
model = TransformerModel()
model.load_state_dict(torch.load("model.pth", map_location="cpu"))
model.eval()

# ===============================
# Home Route
# ===============================
@app.route('/')
def home():
    return render_template("index.html")

# ===============================
# Prediction + Anomaly Route
# ===============================
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input values
        values = request.form['values']
        values = list(map(float, values.split(',')))

        # Validate input length
        if len(values) != 60:
            return render_template("index.html",
                                   prediction_text="⚠ Please enter exactly 60 values.",
                                   anomaly_text="")

        # Convert to numpy and scale
        data = np.array(values).reshape(-1, 1)
        data_scaled = scaler.transform(data)

        # Convert to tensor
        tensor_input = torch.tensor(data_scaled, dtype=torch.float32).unsqueeze(0)

        # Make prediction
        with torch.no_grad():
            pred_scaled = model(tensor_input).item()

        # Inverse scaling
        prediction = scaler.inverse_transform([[pred_scaled]])[0][0]

        # ===============================
        # ANOMALY DETECTION
        # ===============================
        error = abs(prediction - values[-1])
        anomaly = error > threshold

        confidence = (error / threshold) * 100 if threshold != 0 else 0
        confidence = min(confidence, 100)

        return render_template(
            "index.html",
            prediction_text=f"Predicted Next Consumption: {prediction:.3f} kW",
            anomaly_text=f"Anomaly Detected: {'YES ⚠️' if anomaly else 'NO ✅'}",
            confidence_text=f"Anomaly Confidence: {confidence:.2f}%"
        )

    except Exception as e:
        return render_template("index.html",
                               prediction_text="❌ Error in input format.",
                               anomaly_text="")

# ===============================
# Run App
# ===============================
if __name__ == "__main__":
    app.run(debug=True)