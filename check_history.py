
import os
import tensorflow as tf

model_path = r"C:\Users\Pallavi\OneDrive\Desktop\ISR_Lab\lung_cancer_model.keras"

print("Model file exists:", os.path.exists(model_path))

model = tf.keras.models.load_model(model_path)

print("Model loaded successfully!")

