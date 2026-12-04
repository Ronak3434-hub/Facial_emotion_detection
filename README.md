# Facial Emotion Detection – Mental Health Insights

A Streamlit web app that combines **facial emotion recognition** with an **AI-assisted mental health questionnaire**. A CNN trained on 48×48 grayscale face images detects the user's emotion from an uploaded photo or webcam snapshot. Answers to a short questionnaire are analysed by Cohere's language model, and the two are combined into a supportive mental health summary.

> ⚠️ **Disclaimer:** This project is for educational purposes only. It is not a medical or diagnostic tool and is no substitute for professional help. If you are struggling, please reach out to a qualified mental health professional or a local helpline.

## Features

- **Emotion detection from images:** upload a photo or take one with your webcam. Faces are located with OpenCV's Haar cascade and classified by the CNN.
- **Real-time detection:** live webcam feed with bounding boxes and emotion labels (`realtimedetection.py`).
- **Mental health questionnaire:** eight questions about mood, stress, sleep and social connection, analysed by Cohere AI.
- **Combined insight:** the facial emotion (30%) and questionnaire analysis (70%) are merged into one summary with coping suggestions.
- **Chatbot:** a supportive chatbot powered by Cohere.
- **Contact form:** sends messages by email through Gmail SMTP.

## Project structure

```
├── app.py                          # Main Streamlit app (Home, Project, Chatbot, Get in Touch)
├── main.py                         # Standalone Streamlit page: face + questionnaire analysis
├── realtimedetection.py            # Real-time webcam emotion detection (OpenCV window)
├── chatgpt_integration.py          # Cohere-based questionnaire analysis
├── ml.py                           # CNN training script
├── emotion_recognition_model.h5    # Trained model (HDF5)
├── emotion_recognition_model.keras # Trained model (Keras format)
├── images/
│   ├── train/                      # Training images, one folder per emotion
│   └── test/                       # Test images, one folder per emotion
└── requirements.txt
```

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/Ronak3434-hub/Facial_emotion_detection.git
cd Facial_emotion_detection
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install streamlit pillow
```

### 3. Configure environment variables

Create a `.env` file in the project root. It is listed in `.gitignore`, so it won't be committed.

```env
COHERE_API_KEY=your_cohere_api_key
SENDER_EMAIL=your_gmail_address
RECEIVER_EMAIL=address_to_receive_contact_messages
EMAIL_PASSWORD=your_gmail_app_password
```

- Get a Cohere API key at [dashboard.cohere.com](https://dashboard.cohere.com/).
- For Gmail, use an [App Password](https://support.google.com/accounts/answer/185833), not your normal password. The email settings are only needed for the contact form.

## Usage

**Full web app:**

```bash
streamlit run app.py
```

**Face + questionnaire analysis only:**

```bash
streamlit run main.py
```

**Real-time webcam detection** (press `q` to quit):

```bash
python realtimedetection.py
```

## Model

The classifier is a convolutional neural network built with TensorFlow/Keras. `ml.py` trains it.

| Component | Details |
|---|---|
| Input | 48×48 grayscale face images, normalised to [0, 1] |
| Architecture | 3 × [Conv2D (64 → 128 → 256) + BatchNorm + MaxPool + Dropout] → Dense(512) → Dropout(0.5) → Softmax |
| Augmentation | Rotation, shifts, shear, zoom, horizontal flip |
| Training | Adam, categorical cross-entropy, batch size 64, up to 100 epochs |
| Callbacks | Early stopping, learning-rate reduction on plateau, best-model checkpoint |

**Emotion classes used by the app:** angry, disgust, fear, happy, neutral, sad, surprise.

### Dataset

The `images/` folder holds about 37,000 labelled face images (about 29,800 for training and 7,100 for testing) in these classes: anger, contempt, disgust, fear, happy, neutral, sadness and surprise.

### Retraining

```bash
python ml.py
```

This trains on `images/train`, validates on `images/test`, and saves `emotion_recognition_model.h5` and `emotion_recognition_model.keras` in the project root.

## Tech stack

Python · TensorFlow / Keras · OpenCV · Streamlit · Cohere AI · scikit-learn · pandas · NumPy
