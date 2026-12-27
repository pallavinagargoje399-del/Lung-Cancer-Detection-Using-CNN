
import tensorflow as tf
import numpy as np

# Load trained model
model = tf.keras.models.load_model(
    "lung_cancer_model.keras"
)

# Class names
class_names = ["lung_aca", "lung_n", "lung_scc"]

# Image path
image_path = input("Enter CT Scan Image Path: ")

# Load image
img = tf.keras.utils.load_img(
    image_path,
    target_size=(224, 224)
)

# Convert image
img_array = tf.keras.utils.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Predict
prediction = model.predict(img_array)

predicted_class = np.argmax(prediction)

print("\nPrediction Result:")
print("Predicted Class:", class_names[predicted_class])
print("Confidence:", round(float(np.max(prediction)) * 100, 2), "%")
