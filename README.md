# 🎭 Face Emotion Detection

A deep learning-based project that detects and classifies human emotions from facial expressions in real time using a webcam feed. The system uses **OpenCV** for face detection and a **Convolutional Neural Network (CNN)** trained with **TensorFlow/Keras** to recognize emotions such as **Happy**, **Sad**, **Angry**, **Surprised**, and **Neutral**.

---

## 🧠 Features
- Real-time face detection using OpenCV  
- Emotion classification using a CNN model  
- Supports multiple emotion categories  
- Easy integration with camera-based applications  
- Visual representation of detected emotion on screen  

---

## 🧰 Tools & Technologies Used
- **Programming Language:** Python  
- **Libraries:** OpenCV, TensorFlow/Keras, NumPy, Pandas, Matplotlib  
- **Model File:** `model.weights.h5`  
- **Dataset:** FER-2013 (or custom dataset)  

---

## ⚙️ How It Works
1. Capture live video from the webcam using OpenCV.  
2. Detect faces in each frame using Haar Cascade or DNN-based detectors.  
3. Preprocess the face image (resize, grayscale, normalize).  
4. Feed the preprocessed image into a trained CNN model.  
5. Predict and display the emotion label in real time.  

---

## 🚀 Installation

```bash
# Clone this repository
git clone https://github.com/abhishek5482/emotion_detection.git

# Navigate to project directory
cd emotion_detection

# Install required libraries
pip install -r requirements.txt
