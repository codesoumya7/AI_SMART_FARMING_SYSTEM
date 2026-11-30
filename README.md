# AI-Powered Smart Agriculture and Irrigation System

An integrated machine-learning-based agriculture application designed to support data-driven farming decisions through crop recommendation, crop disease detection, irrigation prediction, market price forecasting, and crop yield estimation.

## Overview

The **Smart Agriculture and Irrigation System** brings multiple agricultural machine learning modules together in a web-based application built with Python and Flask.

The system uses agricultural parameters, historical datasets, and trained machine learning models to generate predictions and insights that can assist farmers in making more informed decisions.

Rather than relying on a single prediction model, the application combines different models for different agricultural tasks and provides a common interface to access them.

## Key Features

### 1. Crop Recommendation
- Recommends suitable crops based on agricultural and environmental parameters.
- Accepts Nitrogen (N), Phosphorus (P), Potassium (K), temperature, humidity, soil pH, and rainfall.
- Uses a trained machine learning classification model to generate crop recommendations.

### 2. Crop Disease Detection
- Accepts an uploaded crop leaf image for analysis.
- Uses an EfficientNet-based deep learning model.
- Applies image resizing and model-specific preprocessing before inference.
- Displays the top three predicted disease classes along with their confidence scores.

### 3. Smart Irrigation Advisory
- Predicts irrigation requirements using soil conditions, rainfall, season, crop, and district information.
- Uses a trained regression model to estimate water requirements.
- Converts the prediction into an irrigation advisory.

### 4. Market Price Forecasting
- Uses historical commodity and mandi-market data.
- Processes commodity, mandi location, modal price, year, and month as model inputs.
- Uses an LSTM-based model to estimate future market prices.

### 5. Crop Yield Prediction
- Estimates crop yield using agricultural and production-related parameters.
- Uses a trained Random Forest regression model.
- Applies categorical encoding and feature scaling before prediction.
- Considers crop, year, season, state, area, production, rainfall, fertilizer, and pesticide inputs.

### 6. Subsidy Information
- Provides access to agricultural subsidy information stored in a JSON dataset.
- Presents the available information through the web interface.

### 7. User Management and Dashboard
- User registration and login.
- Password hashing for registered user accounts.
- Session-based access to the application.
- Activity tracking for prediction modules.
- Admin dashboard with user activity and feedback analytics.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript, Jinja2 |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras, EfficientNet, LSTM |
| Data Processing | NumPy, Pandas |
| Model Persistence | Joblib |
| Database | SQLite, Flask-SQLAlchemy |
| Version Control | Git, Git LFS |

## Project Structure

```text
AI_SMART_FARMING_SYSTEM/
│
├── app.py
├── requirements.txt
├── .env
├── .gitignore
├── .gitattributes
│
├── model/
│   ├── EfficientNet_SAFE.keras
│   ├── class_indices_EfficientNet.json
│   ├── crop_model.pkl
│   ├── irrigation_model.pkl
│   ├── label_encoder.pkl
│   ├── lstm_model.h5
│   ├── scaler.pkl
│   ├── yield_model.pkl
│   ├── yield_encoders.pkl
│   ├── yield_scaler.pkl
│   └── arima_results_all_commodities.pkl
│
├── utils/
│   ├── arima_utils.py
│   ├── crop_utils.py
│   ├── image_utils.py
│   └── yield_utils.py
│
├── templates/
│   ├── admin.html
│   ├── admin_login.html
│   ├── dashboard.html
│   ├── crop.html
│   ├── disease.html
│   ├── irrigation.html
│   ├── forecast.html
│   ├── yield.html
│   └── ...
│
├── static/
│   ├── css/
│   ├── js/
│   ├── images/
│   └── uploads/
│
├── smart-farming-ai/
│   └── backend/
│       ├── app.py
│       └── requirements.txt
│
├── crop_yield.csv
├── merged.csv
└── subsidies.json
```

*Note: Generated files such as virtual environments, Python cache folders, and local database files are excluded from version control.*

## Getting Started

### Prerequisites

- Python installed on your system.
- Git installed.
- Git LFS installed.
- A GitHub account to clone the repository.

### 1. Clone the Repository

```bash
git clone https://github.com/codesoumya7/AI_SMART_FARMING_SYSTEM.git
cd AI_SMART_FARMING_SYSTEM
```

### 2. Download Git LFS Model Files

The repository uses Git LFS to store large machine learning model files.

```bash
git lfs install
git lfs pull
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**macOS/Linux:**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Environment Variables

Create a `.env` file in the project root and configure the application's secret key:

```env
SECRET_KEY=your_generated_secret_key
```

Generate a secure key using:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

Do not commit your `.env` file or publish secret keys.

### 6. Run the Application

```bash
python app.py
```

Open the local application in your browser:

```text
http://127.0.0.1:5000/
```

The application initializes its local SQLite database when it starts.

## Machine Learning Models

The application uses separately trained models for different prediction tasks.

| Model Artifact | Purpose |
|---|---|
| `crop_model.pkl` | Crop recommendation |
| `EfficientNet_SAFE.keras` | Crop disease classification |
| `irrigation_model.pkl` | Irrigation requirement prediction |
| `lstm_model.h5` | Market price forecasting |
| `yield_model.pkl` | Crop yield estimation |
| `arima_results_all_commodities.pkl` | Stored ARIMA forecasting results |
| `class_indices_EfficientNet.json` | Disease class mapping |

The associated encoders and scalers are stored alongside the trained models to maintain consistent preprocessing during inference.

## Data and Model Files

The repository includes agricultural datasets, preprocessing utilities, trained model artifacts, and supporting JSON data.

Large model files are managed using **Git Large File Storage (Git LFS)**.

## Important Notes

- Model predictions depend on the quality and coverage of the underlying training datasets.
- The application is intended as a decision-support and educational project, not a replacement for professional agricultural advice.
- Keep API keys, database credentials, and application secrets outside the source code.
- The application should be tested locally and configured for production before public deployment.

## Future Improvements

- Deploy the application with a publicly accessible web interface.
- Improve model evaluation and validation across different agricultural regions.
- Add more crop varieties and disease classes.
- Improve production database and application security.
- Expand real-time weather and agricultural data integration.

## Author

Developed as an AI/ML-focused Smart Agriculture project using machine learning, deep learning, data processing, and web application development.

---

**Repository:** [AI_SMART_FARMING_SYSTEM](https://github.com/codesoumya7/AI_SMART_FARMING_SYSTEM)
