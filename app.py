# ================== IMPORTS ==================
import os
import json
import joblib
import numpy as np
import pandas as pd
from flask import request
from datetime import datetime

from flask import Flask, render_template, request, session, redirect
from flask_sqlalchemy import SQLAlchemy

from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.utils import load_img, img_to_array
from tensorflow.keras.saving import register_keras_serializable

from utils.arima_utils import get_all_commodities, get_forecast_details

import sqlite3
def get_db():
    return sqlite3.connect("database.db")

def init_db():
    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()

    # Table 1
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS weather_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT,
        city TEXT,
        temperature REAL,
        condition TEXT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """)

    # Table 2 (Feedback)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_input TEXT,
        ai_response TEXT,
        rating INTEGER,
        correct BOOLEAN,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """)

    conn.commit()
    conn.close()



# ================== LOAD DATA ==================
print("RUNNING THIS FILE NOW")

df_global = pd.read_csv("merged.csv")


# ================== ENCODERS ==================
commodity_encoder = LabelEncoder()
mandi_encoder = LabelEncoder()

commodity_encoder.fit(df_global["commodity"])
mandi_encoder.fit(df_global["mandi_location"])


# ================== LOAD MODELS ==================
lstm_model = load_model("model/lstm_model.h5", compile=False)
lstm_scaler = joblib.load("model/scaler.pkl")


# ================== FLASK APP ==================
import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))
app.secret_key = "secret123"

app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///" + os.path.join(BASE_DIR, "history.db")
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)

# ✅ FIX HERE (DEFINE BEFORE USING)
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static/uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# =====================================================
# DATABASE MODELS
# =====================================================
from werkzeug.security import generate_password_hash, check_password_hash

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), unique=True)
    password = db.Column(db.String(200))
    role = db.Column(db.String(20))

class Activity(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'))
    module = db.Column(db.String(50))
    input_data = db.Column(db.Text)
    result = db.Column(db.Text)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)    

# =====================================================
# HELPER FUNCTION
# =====================================================
def save_activity(module, input_data, result):
    if "user_id" in session:
        log = Activity(
            user_id=session["user_id"],
            module=module,
            input_data=str(input_data),
            result=str(result)
        )
        db.session.add(log)
        db.session.commit()

# =====================================================
# MODEL LOADING FIX
# =====================================================
@register_keras_serializable()
def efficientnet_preprocessing(x):
    return preprocess_input(x)

# Load ML models
crop_model = joblib.load("model/crop_model.pkl")
crop_label_encoder = joblib.load("model/label_encoder.pkl")

irrigation_model = joblib.load("model/irrigation_model.pkl")

yield_model = joblib.load("model/yield_model.pkl")
yield_encoders = joblib.load("model/yield_encoders.pkl")
yield_scaler = joblib.load("model/yield_scaler.pkl")

disease_model = load_model(
    "model/EfficientNet_SAFE.keras",
    custom_objects={"efficientnet_preprocessing": efficientnet_preprocessing},
    compile=False
)

with open("model/class_indices_EfficientNet.json") as f:
    class_indices = json.load(f)

DISEASE_CLASSES = {int(v): k for k, v in class_indices.items()}

# =====================================================
# CONSTANTS
# =====================================================
SEASON_MAP = {"kharif": 0, "rabi": 1, "summer": 2}
CROP_MAP = {"rice": 0, "maize": 1, "wheat": 2, "cotton": 3, "sugarcane": 4}
DISTRICT_MAP = {"Chennai": 0, "Coimbatore": 1, "Madurai": 2, "Trichy": 3, "Salem": 4}

# =====================================================
# AUTH
# =====================================================

@app.route("/register", methods=["GET","POST"])
def register():
    if request.method == "POST":
        username = request.form["username"]
        password = generate_password_hash(request.form["password"])

        existing = User.query.filter_by(username=username).first()
        if existing:
            return "User already exists!"

        user = User(username=username, password=password, role="user")
        db.session.add(user)
        db.session.commit()

        return redirect("/login")

    return render_template("register.html")



@app.route("/login", methods=["GET","POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        user = User.query.filter_by(username=username).first()

        if user and check_password_hash(user.password, password):
            session["user_id"] = user.id
            session["username"] = user.username
            session["role"] = user.role
            session.permanent = True

            # ✅ CORRECT REDIRECTION
            if user.role == "admin":
                return redirect("/admin")
            else:
                return redirect("/dashboard")

        else:
            return render_template("login.html", error="Invalid credentials")

    return render_template("login.html")





from werkzeug.security import check_password_hash
from flask import request, redirect, render_template, session


@app.route("/admin-login", methods=["GET","POST"])
def admin_login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        # TEMP ADMIN LOGIN
        if username == "admin" and password == "admin123":
            session["user_id"] = 1
            session["username"] = "admin"   # ✅ IMPORTANT FIX
            session["role"] = "admin"
            session.permanent = True

            return redirect("/admin")

        return render_template("admin_login.html", error="Invalid credentials")

    return render_template("admin_login.html")


@app.route('/save-weather', methods=['POST'])
def save_weather():
    data = request.json
    username = session.get("username", "guest")

    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO weather_logs (username, city, temperature, condition)
        VALUES (?, ?, ?, ?)
    """, (
        username,
        data.get("city"),
        data.get("temp"),
        data.get("condition")
    ))

    conn.commit()
    conn.close()

    return {"status": "saved"}



@app.route('/admin-data')
def admin_data():
    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM weather_logs ORDER BY timestamp DESC")
    rows = cursor.fetchall()

    conn.close()

    return {"data": rows}


@app.route("/user-choice")
def user_choice():
    return render_template("user_choice.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")

# =====================================================
# DASHBOARD & ENTRY
# =====================================================
@app.route("/")
def home():
    return render_template("entry.html")

app.config['SESSION_TYPE'] = 'filesystem'
app.config['SESSION_PERMANENT'] = True

@app.route('/dashboard')
def dashboard():
    if 'username' not in session:
        return redirect('/login')

    # 🔥 GET USAGE DATA
    from collections import Counter

    activities = Activity.query.all()
    modules = [a.module for a in activities]

    count = Counter(modules)

    labels = ["Crop", "Disease", "Irrigation", "Market", "Yield"]
    values = [
        count.get("Crop", 0),
        count.get("Disease", 0),
        count.get("Irrigation", 0),
        count.get("Market", 0),
        count.get("Yield", 0)
    ]

    return render_template(
        "dashboard.html",
        username=session['username'],
        role=session['role'],
        labels=labels,
        values=values
    )
# =====================================================
# ADMIN
# =====================================================
@app.route('/admin')
def admin():
    if 'role' not in session or session['role'] != 'admin':
        return redirect('/dashboard')

    conn = get_db()
    cursor = conn.cursor()

    # Avg Rating
    cursor.execute("SELECT AVG(rating) FROM feedback")
    avg_rating = cursor.fetchone()[0] or 0

    # Accuracy
    cursor.execute("SELECT COUNT(*) FROM feedback WHERE correct = 1")
    correct = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM feedback")
    total = cursor.fetchone()[0]

    accuracy = (correct / total * 100) if total > 0 else 0

    # Pie chart data
    wrong = total - correct

    # Line chart (feedback per day)
    cursor.execute("""
        SELECT DATE(timestamp), COUNT(*)
        FROM feedback
        GROUP BY DATE(timestamp)
        ORDER BY DATE(timestamp)
    """)
    trend_data = cursor.fetchall()

    dates = [row[0] for row in trend_data]
    counts = [row[1] for row in trend_data]

    conn.close()

    users = User.query.all()
    activities = Activity.query.order_by(Activity.id.desc()).all()

    return render_template(
        "admin.html",
        users=users,
        activities=activities,
        avg_rating=round(avg_rating,2),
        accuracy=round(accuracy,2),
        total_feedback=total,
        correct=correct,
        wrong=wrong,
        dates=dates,
        counts=counts
    )
# =====================================================
# CROP
# =====================================================
@app.route('/crop', methods=['GET', 'POST'])
def crop():
    if request.method == 'POST':
        N = request.form['N']
        P = request.form['P']
        K = request.form['K']
        temperature = request.form['temperature']
        humidity = request.form['humidity']
        ph = request.form['ph']
        rainfall = request.form['rainfall']

        # your model prediction here
        result = "Rice"  # replace with model

        return render_template('crop.html', result=result)

    return render_template('crop.html')

@app.route("/predict-crop", methods=["POST"])
def predict_crop():
    f = request.form

    X = np.array([[float(f["N"]), float(f["P"]), float(f["K"]),
                   float(f["temperature"]), float(f["humidity"]),
                   float(f["ph"]), float(f["rainfall"])]])
    pred = crop_model.predict(X)[0]
    crop_name = crop_label_encoder.inverse_transform([pred])[0]

    save_activity("Crop", f, crop_name)

    return render_template("crop.html", result=crop_name)

# =====================================================
# DISEASE
# =====================================================
@app.route("/disease", methods=["GET","POST"])
def disease():
    if request.method == "POST":
        file = request.files["leaf"]

        path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(path)

        img = load_img(path, target_size=(224,224))
        arr = preprocess_input(img_to_array(img))
        arr = np.expand_dims(arr, axis=0)

        preds = disease_model.predict(arr)[0]
        top_idx = np.argsort(preds)[::-1][:3]

        results = [
            {"name": DISEASE_CLASSES[i], "confidence": round(float(preds[i]) * 100, 2)}
            for i in top_idx
        ]

        save_activity("Disease", "image", results[0]["name"])

        return render_template("disease.html", predictions=results)

    return render_template("disease.html")

# =====================================================
# IRRIGATION
# =====================================================
@app.route("/irrigation", methods=["GET","POST"])
def irrigation():
    if request.method == "POST":
        f = request.form

        X = np.array([[float(f["soil"]), float(f["rainfall"]),
                       SEASON_MAP[f["season"]],
                       CROP_MAP[f["crop"]],
                       DISTRICT_MAP[f["district"]]]])

        water = irrigation_model.predict(X)[0]
        status = "Irrigation Required" if water > 5 else "No Irrigation Needed"

        save_activity("Irrigation", f, status)

        return render_template("irrigation.html",
                               water=round(float(water),2),
                               status=status,
                               districts=DISTRICT_MAP.keys(),
                               crops=CROP_MAP.keys(),
                               seasons=SEASON_MAP.keys())

    return render_template("irrigation.html",
                           districts=DISTRICT_MAP.keys(),
                           crops=CROP_MAP.keys(),
                           seasons=SEASON_MAP.keys())

# =====================================================
# MARKET
# =====================================================
@app.route("/market", methods=["GET","POST"])
def market():
    import pandas as pd
    
    df = pd.read_csv("merged.csv")
    commodities = sorted(df["commodity"].dropna().unique())

    if request.method == "POST":
        commodity = request.form.get("commodity")   # ✅ FIRST define

        if not commodity:
            return render_template("forecast.html", commodities=commodities)

        filtered = df[df["commodity"] == commodity]

        if filtered.empty:
            return render_template("forecast.html", commodities=commodities)

        latest = filtered.sort_values(by="date", ascending=False).iloc[0]

        predicted_price = predict_lstm(latest)

        return render_template("forecast.html",
                               commodities=commodities,
                               selected=commodity,
                               data=latest.to_dict(),
                               prediction=round(predicted_price, 2))

    return render_template("forecast.html", commodities=commodities)
# =====================================================
# YIELD
# =====================================================
@app.route("/yield", methods=["GET","POST"])
def yield_pred():
    crops = yield_encoders["Crop"].classes_.tolist()
    seasons = yield_encoders["Season"].classes_.tolist()
    states = yield_encoders["State"].classes_.tolist()

    if request.method == "POST":
        f = request.form

        crop = yield_encoders["Crop"].transform([f["crop"]])[0]
        season = yield_encoders["Season"].transform([f["season"]])[0]
        state = yield_encoders["State"].transform([f["state"]])[0]

        values = yield_scaler.transform([[
            crop,
            int(f["year"]),
            season,
            state,
            np.log1p(float(f["area"])),
            np.log1p(float(f["production"])),
            float(f["rain"]),
            np.log1p(float(f["fertilizer"])),
            np.log1p(float(f["pesticide"]))
        ]])

        result = yield_model.predict(values)[0]

        save_activity("Yield", f, result)

        return render_template("yield.html",
                               result=result,
                               crops=crops,
                               seasons=seasons,
                               states=states)

    return render_template("yield.html",
                           crops=crops,
                           seasons=seasons,
                           states=states)


from flask import request, jsonify
import sqlite3

@app.route('/submit_feedback', methods=['POST'])
def submit_feedback():
    data = request.get_json()

    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO feedback (user_input, ai_response, rating, correct)
        VALUES (?, ?, ?, ?)
    """, (
        data['user_input'],
        data['ai_response'],
        data['rating'],
        data['correct']
    ))

    conn.commit()
    conn.close()

    return jsonify({"status": "success"})



@app.route('/admin/analytics')
def analytics():
    conn = get_db()
    cursor = conn.cursor()

    # Avg Rating
    cursor.execute("SELECT AVG(rating) FROM feedback")
    avg_rating = cursor.fetchone()[0]

    # Accuracy %
    cursor.execute("SELECT COUNT(*) FROM feedback WHERE correct = 1")
    correct = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM feedback")
    total = cursor.fetchone()[0]

    accuracy = (correct / total * 100) if total > 0 else 0

    conn.close()

    return {
        "avg_rating": avg_rating,
        "accuracy": accuracy,
        "total_feedback": total
    }

# =====================================================
# SUBSIDY
# =====================================================
@app.route("/subsidy")
def subsidy():
    with open("subsidies.json") as f:
        data = json.load(f)

    return render_template("subsidy.html", subsidies=data)

# =====================================================

lstm_model = load_model("model/lstm_model.h5", compile=False)
lstm_scaler = joblib.load("model/scaler.pkl")
def predict_lstm(input_data):
    data = lstm_scaler.transform([input_data])
    
    # reshape for LSTM
    data = np.array(data).reshape((1, 1, len(input_data)))
    
    prediction = lstm_model.predict(data)
    
    return float(prediction[0][0])


def predict_lstm(row):
    # encode categorical
    commodity = commodity_encoder.transform([row["commodity"]])[0]
    mandi = mandi_encoder.transform([row["mandi_location"]])[0]

    # numeric features
    modal_price = float(row["modal_price"])
    year = int(row["year"])
    month = int(row["month"])

    # ✅ NOW 5 FEATURES (CORRECT)
    input_data = [commodity, mandi, modal_price, year, month]

    # scale
    data = lstm_scaler.transform([input_data])

    # reshape for LSTM
    data = np.array(data).reshape((1, 1, len(input_data)))

    prediction = lstm_model.predict(data)

    return float(prediction[0][0])

init_db()

if __name__ == "__main__":
    with app.app_context():
        db.create_all()

    app.run(debug=True)
