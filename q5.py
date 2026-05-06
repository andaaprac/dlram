# ============================================================
# MEDICAL IMAGE CLASSIFICATION USING CNN + SGD OPTIMIZER
# ============================================================
# Problem Statement:
# Implement Stochastic Gradient Descent (SGD)
# optimizer in a deep learning model for
# medical image classification.
#
# Classes:
# 0 -> Normal
# 1 -> Pneumonia
# ============================================================

# Install required libraries first:
# pip install tensorflow opencv-python matplotlib

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten, Dense, Dropout
from tensorflow.keras.optimizers import SGD
from sklearn.model_selection import train_test_split

# ============================================================
# STEP 1: LOAD DATASET
# ============================================================

dataset_path = "D:/viit material/DL/Datasets for DL Practical/Q5_Code/QUESTION_4_TO_7"

images = []
labels = []

IMG_SIZE = 128

# Read all images
for file in os.listdir(dataset_path):

    img_path = os.path.join(dataset_path, file)

    # Read image
    img = cv2.imread(img_path)

    # Skip if image not loaded
    if img is None:
        continue

    # Resize image
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    # Normalize image
    img = img / 255.0

    images.append(img)

    # Label assignment
    if "normal" in file.lower():
        labels.append(0)

    elif "pnemonia" in file.lower():
        labels.append(1)

# Convert into numpy arrays
X = np.array(images)
y = np.array(labels)

print("Total Images:", len(X))
print("Labels:", y)

# ============================================================
# STEP 2: SPLIT DATASET
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Images:", len(X_train))
print("Testing Images:", len(X_test))

# ============================================================
# STEP 3: BUILD CNN MODEL
# ============================================================

model = Sequential()

# Convolution Layer 1
model.add(Conv2D(
    32,
    (3,3),
    activation='relu',
    input_shape=(128,128,3)
))

model.add(MaxPooling2D(pool_size=(2,2)))

# Convolution Layer 2
model.add(Conv2D(
    64,
    (3,3),
    activation='relu'
))

model.add(MaxPooling2D(pool_size=(2,2)))

# Flatten Layer
model.add(Flatten())

# Fully Connected Layer
model.add(Dense(128, activation='relu'))

model.add(Dropout(0.5))

# Output Layer
model.add(Dense(1, activation='sigmoid'))

# ============================================================
# STEP 4: SGD OPTIMIZER
# ============================================================

sgd = SGD(
    learning_rate=0.01,
    momentum=0.9
)

# Compile model
model.compile(
    optimizer=sgd,
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# ============================================================
# STEP 5: TRAIN MODEL
# ============================================================

history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=4,
    validation_data=(X_test, y_test)
)

# ============================================================
# STEP 6: EVALUATE MODEL
# ============================================================

loss, accuracy = model.evaluate(X_test, y_test)

print("\nTest Accuracy:", accuracy * 100)

# ============================================================
# STEP 7: PREDICTION
# ============================================================

prediction = model.predict(X_test)

print("\nPredictions:\n")

for i in range(len(prediction)):

    if prediction[i] > 0.5:
        predicted = "Pneumonia"
    else:
        predicted = "Normal"

    actual = "Pneumonia" if y_test[i] == 1 else "Normal"

    print("Actual:", actual,
          "| Predicted:", predicted)

# ============================================================
# STEP 8: DISPLAY SAMPLE IMAGE
# ============================================================

plt.imshow(X_test[0])
plt.title("Sample Test Image")
plt.axis("off")
plt.show()

# ============================================================
# STEP 9: SAVE MODEL
# ============================================================

model.save("medical_sgd_model.h5")

print("\nModel Saved Successfully!")

# ============================================================
# SGD FORMULA
# ============================================================

# Weight Update Formula:
#
# w = w - learning_rate * gradient
#
# SGD updates weights after every training sample.
#
# Advantages:
# - Faster training
# - Less memory usage
# - Works well for deep learning
#
# ============================================================



'''
5. Implement gradient descent optimizers (Stochastic  gradient descent SGD) in a deep learning model for medical image classification .

Aim
To implement a Deep Learning model for medical image classification using a Convolutional Neural Network (CNN) and Stochastic Gradient Descent (SGD) optimizer for classifying chest X-ray images as Normal or Pneumonia.
________________________________________
Theory
Medical image classification is an important application of Deep Learning in healthcare. It helps in automatically detecting diseases from medical images such as X-rays, CT scans, and MRI scans.
In this project, a Convolutional Neural Network (CNN) is used for feature extraction and image classification. CNN is a specialized neural network designed for image processing tasks. It automatically learns important features like edges, textures, and patterns from images.
The model consists of:
	Convolution layers for feature extraction 
	Pooling layers for dimensionality reduction 
	Fully connected dense layers for classification 
The chest X-ray images are first:
	Loaded 
	Resized 
	Normalized 
After preprocessing, the images are given to the CNN model for training.
The Stochastic Gradient Descent (SGD) optimizer is used to update the weights of the neural network during training. SGD improves the model by minimizing the loss function using small batches of data.
The weight update equation used in SGD is:
w_new=w_old-η ∂L/∂w
Where:
	w= Weight 
	η= Learning rate 
	L= Loss function 
Advantages of SGD:
	Faster training 
	Reduced memory usage 
	Better optimization for large datasets 
The trained model predicts whether the medical image belongs to:
	Normal class 
	Pneumonia class 
This system helps in reducing manual diagnosis effort and supports medical professionals in disease detection.
________________________________________
Conclusion
The project successfully implemented a Deep Learning-based medical image classification system using CNN and SGD optimizer. The model was trained on chest X-ray images to classify them as Normal or Pneumonia.
The SGD optimizer effectively updated the network weights and improved model performance during training. The system demonstrated how Deep Learning can be applied in healthcare for automatic disease detection from medical images.
This project provides a simple and efficient approach for medical image analysis and can be further improved using larger datasets, advanced CNN architectures, and data augmentation techniques for higher accuracy.

'''