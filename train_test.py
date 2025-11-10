# train_test.py

import os
import joblib
import numpy as np
import tensorflow as tf
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from ravdess_emotion_recognizer import RAVDESSEmotionRecognizer


if __name__ == "__main__":
    # =========================
    # CONFIG
    # =========================
    dataset_path = "C:/Users/rajv8/OneDrive/Documents/MCA AI-ML/Minor Project/project dataset"
    model_path = "C:/Users/rajv8/OneDrive/Documents/MCA AI-ML/Minor Project/ravdess_multimodal_model.h5"
    encoder_path = "label_encoder.joblib"
    data_path = "preprocessed_ravdess_data.npz"    

    recognizer = RAVDESSEmotionRecognizer(dataset_path)

    # =========================
    # TRAIN IF MODEL MISSING
    # =========================
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}. Training a new model...")
        recognizer.train_model(save_path=model_path)
        # Save label encoder
        joblib.dump(recognizer.label_encoder, encoder_path)
        print(f"Label encoder saved to {encoder_path}")
    else:
        print(f"Found existing model at {model_path}. Skipping training.")

    # =========================
    # LOAD MODEL + DATA
    # =========================
    print("\nLoading saved model, data, and encoder...")
    model = tf.keras.models.load_model(model_path)

    with np.load(data_path) as data:
        X_video_test = data['X_video_test']
        X_audio_test = data['X_audio_test']
        y_test = data['y_test']

    label_encoder = joblib.load(encoder_path)
    print("Assets loaded successfully.")

    # =========================
    # EVALUATION
    # =========================
    print("\nGenerating predictions...")
    y_pred_probs = model.predict([X_video_test, X_audio_test])
    y_pred_classes = np.argmax(y_pred_probs, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)

    overall_accuracy = accuracy_score(y_true_classes, y_pred_classes)
    print(f"\nOverall Test Accuracy: {overall_accuracy:.4f} ({overall_accuracy * 100:.2f}%)")

    print("\nClassification Report:")
    print(classification_report(y_true_classes, y_pred_classes, target_names=label_encoder.classes_))

    print("\nGenerating confusion matrix...")
    cm = confusion_matrix(y_true_classes, y_pred_classes)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("saved_model_confusion_matrix.png")
    plt.show()
