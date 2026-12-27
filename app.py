
import os
import sqlite3
import numpy as np
import tensorflow as tf

from flask import Flask, render_template, request, session, redirect,url_for
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)
app.secret_key = os.environ.get(
    "SECRET_KEY",
    "lungcare-local-development-key"
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE = os.path.join(BASE_DIR, "lungcare.db")

MODEL_PATH = os.path.join(BASE_DIR,"..", "lung_cancer_model.keras")

UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Load trained CNN model
model = tf.keras.models.load_model(MODEL_PATH)

class_names = ["lung_aca", "lung_n", "lung_scc"]

@app.route("/welcome")
def welcome():
    return render_template("welcome.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":

        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        conn = sqlite3.connect(DATABASE)
        cursor = conn.cursor()

        cursor.execute(
            "SELECT id, name, password FROM users WHERE email = ?",
            (email,)
        )

        user = cursor.fetchone()
        conn.close()

        if user and check_password_hash(user[2], password):
            session["user_id"] = user[0]
            session["user_name"] = user[1]

            return redirect(url_for("dashboard"))

        return render_template(
            "login.html",
            error="Invalid email or password. Please try again."
        )

    return render_template("login.html")


@app.route("/dashboard")
def dashboard():

    if "user_id" not in session:
        return redirect(url_for("login"))

    return render_template("dashboard.html")


@app.route("/logout")
def logout():

    session.clear()

    return redirect(url_for("login"))

@app.route("/history")
def history():

    if "user_id" not in session:
        return redirect(url_for("login"))

    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT image_filename, predicted_class, confidence, created_at
        FROM prediction_history
        WHERE user_id = ?
        ORDER BY created_at DESC
    """, (session["user_id"],))

    history_records = cursor.fetchall()
    conn.close()

    return render_template(
        "history.html",
        history=history_records
    )

@app.route("/profile")
def profile():

    if "user_id" not in session:
        return redirect(url_for("login"))

    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()

    cursor.execute(
        "SELECT name, email FROM users WHERE id = ?",
        (session["user_id"],)
    )

    user = cursor.fetchone()
    conn.close()

    if user is None:
        session.clear()
        return redirect(url_for("login"))

    return render_template("profile.html", user=user)

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":

        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not name or not email or not password:
            return "Please fill all the fields."

        if len(password) < 6:
            return "Password must contain at least 6 characters."

        hashed_password = generate_password_hash(password)

        try:
            conn = sqlite3.connect(DATABASE)
            cursor = conn.cursor()

            cursor.execute(
                "INSERT INTO users (name, email, password) VALUES (?, ?, ?)",
                (name, email, hashed_password)
            )

            conn.commit()
            conn.close()

            return render_template("login.html",
                                   message="Account created successfully! Please login.")

        except sqlite3.IntegrityError:
            conn.close()
            return "This email is already registered. Please login."

    return render_template("register.html")

@app.route("/", methods=["GET", "POST"])
def index():

    if "user_id" not in session:
        return redirect(url_for("login"))
    
    result = None
    confidence = None
    image_path = None
    error = None

    if request.method == "POST":
        if "image" not in request.files:
            error = "Please select an image."
            return render_template("index.html", error=error)

        file = request.files["image"]

        if file.filename == "":
            error = "No image selected."
            return render_template("index.html", error=error)

        if not file.filename.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):
            error = "Please upload JPG, JPEG or PNG image."
            return render_template("index.html", error=error)

        filename = secure_filename(file.filename)
        save_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(save_path)

        img = tf.keras.utils.load_img(
            save_path,
            target_size=(224, 224),
            color_mode="rgb"  
                      )

        img_array = tf.keras.utils.img_to_array(img)
        img_array = img_array / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        prediction = model.predict(img_array, verbose=0)

        predicted_index = int(np.argmax(prediction))
        result = class_names[predicted_index]
        confidence = round(
            float(np.max(prediction)) * 100, 2
        )

        image_path = "static/uploads/" + filename
        conn = sqlite3.connect(DATABASE)
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO prediction_history
            (user_id, image_filename, predicted_class, confidence)
            VALUES (?, ?, ?, ?)
        """, (
            session["user_id"],
            filename,
            result,
            confidence
        ))

        conn.commit()
        conn.close()


    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        image_path=image_path,
        error=error
    )

if __name__ == "__main__":
    app.run(debug=True)
