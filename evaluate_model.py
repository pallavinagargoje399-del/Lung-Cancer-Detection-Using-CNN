
import os
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Dataset path
dataset_path = r"C:\Users\Pallavi\Downloads\archive\lung_colon_image_set\lung_image_sets"

# Model path
model_path = r"C:\Users\Pallavi\OneDrive\Desktop\ISR_Lab\lung_cancer_model.keras"

# Load trained model
model = tf.keras.models.load_model(model_path)
print("CNN Model Loaded Successfully!")

# Load dataset
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode="categorical",
    subset="training",
    shuffle=False
)

validation_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

# Evaluate model
train_loss, train_accuracy = model.evaluate(train_data)
val_loss, val_accuracy = model.evaluate(validation_data)

print("\nMODEL PERFORMANCE")
print("Training Accuracy:", round(train_accuracy * 100, 2), "%")
print("Validation Accuracy:", round(val_accuracy * 100, 2), "%")
print("Training Loss:", round(train_loss, 4))
print("Validation Loss:", round(val_loss, 4))

# Accuracy comparison graph
plt.figure(figsize=(8, 5))
plt.bar(
    ["Training Accuracy", "Validation Accuracy"],
    [train_accuracy * 100, val_accuracy * 100]
)
plt.ylabel("Accuracy (%)")
plt.title("CNN Model Accuracy")
plt.savefig("accuracy_graph.png")
plt.show()

# Loss comparison graph
plt.figure(figsize=(8, 5))
plt.bar(
    ["Training Loss", "Validation Loss"],
    [train_loss, val_loss]
)
plt.ylabel("Loss")
plt.title("CNN Model Loss")
plt.savefig("loss_graph.png")
plt.show()

print("Both graphs saved successfully!")
