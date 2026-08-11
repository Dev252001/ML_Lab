# -*- coding: utf-8 -*-
"""
MNIST Digit Classification Project
Author: Devashish Pandey
Description: Handwritten digit classification using ANN (Keras)
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import numpy as np

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

print("Training shape:", x_train.shape)
print("Testing shape:", x_test.shape)
print("First label:", y_train[0])   # FIXED bracket error

plt.figure(figsize=(7,7))
for i in range(9):
    plt.subplot(3,3,i+1)
    plt.imshow(x_train[i], cmap='gray')
    plt.title(f"Digit: {y_train[i]}")
    plt.axis('off')
plt.suptitle("Sample Training Images")
plt.show()

x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

model = models.Sequential([
    layers.Flatten(input_shape=(28,28)),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.2),  # ⭐ NEW (prevents overfitting)
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])

model.summary()

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    x_train, y_train,
    epochs=7,                
    batch_size=32,
    validation_split=0.1
)

plt.figure(figsize=(12,5))

# Accuracy
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.title("Accuracy Graph")
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title("Loss Graph")
plt.legend()

plt.show()

loss, accuracy = model.evaluate(x_test, y_test)
print("Test Accuracy:", accuracy)

predictions = model.predict(x_test)

plt.figure(figsize=(8,8))
for i in range(9):
    plt.subplot(3,3,i+1)
    plt.imshow(x_test[i], cmap='gray')

    pred = np.argmax(predictions[i])
    actual = y_test[i]

    color = 'green' if pred == actual else 'red'  
    plt.title(f"P:{pred} A:{actual}", color=color)
    plt.axis('off')

plt.suptitle("Prediction Results (Green = Correct, Red = Wrong)")
plt.show()