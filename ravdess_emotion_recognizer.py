# ravdess_emotion_recognizer.py

import os
import cv2
import numpy as np
import librosa
import joblib
import tensorflow as tf
import subprocess
import imageio_ffmpeg as ffmpeg
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Dense, LSTM, Conv2D, MaxPooling2D, Dropout,
    BatchNormalization, Concatenate, GlobalAveragePooling2D
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')


class RAVDESSEmotionRecognizer:
    def __init__(self, dataset_path):
        self.dataset_path = dataset_path
        self.emotions = {
            '01': 'neutral',
            '02': 'calm',
            '03': 'happy',
            '04': 'sad',
            '05': 'angry',
            '06': 'fearful',
            '07': 'disgust',
            '08': 'surprised'
        }
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.label_encoder = LabelEncoder()

    def parse_filename(self, filename):
        parts = filename.split('-')
        if len(parts) >= 3:
            emotion_code = parts[2]
            return self.emotions.get(emotion_code, 'unknown')
        return 'unknown'

    def extract_faces_from_video(self, video_path, max_frames=30):
        cap = cv2.VideoCapture(video_path)
        faces, frame_count = [], 0
        while cap.isOpened() and frame_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            detected_faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
            )
            for (x, y, w, h) in detected_faces:
                face = gray[y:y+h, x:x+w]
                face_resized = cv2.resize(face, (48, 48))
                faces.append(face_resized)
                break
            frame_count += 1
        cap.release()
        return np.array(faces)

    def extract_audio_features(self, video_path):
        try:
            temp_audio = "temp_audio.wav"
            ffmpeg_path = ffmpeg.get_ffmpeg_exe()  # finds the correct ffmpeg.exe
            command = [
                ffmpeg_path,
                "-i", video_path,
                "-vn",
                "-acodec", "pcm_s16le",
                "-ar", "22050",
                "-ac", "1",
                temp_audio,
                "-y",   # overwrite
                "-loglevel", "quiet"
                ]
            subprocess.run(command, check=True)
            audio, sr = librosa.load(temp_audio, sr=22050)
            mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
            chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
            spectral_contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)
            tonnetz = librosa.feature.tonnetz(y=audio, sr=sr)

            features = np.concatenate([
                np.mean(mfccs, axis=1),
                np.mean(chroma, axis=1),
                np.mean(spectral_contrast, axis=1),
                np.mean(tonnetz, axis=1)
                ])
            if os.path.exists(temp_audio):
                os.remove(temp_audio)
                return features

        except Exception as e:
            print(f"❌ Error extracting audio features from {video_path}: {e}")
            return np.zeros(33)

    def load_data(self):
        video_features, audio_features, labels = [], [], []
        video_files = []
        for root, dirs, files in os.walk(self.dataset_path):
            for file in files:
                if file.endswith('.mp4'):
                    video_files.append((file, os.path.join(root, file)))
        print(f"Found {len(video_files)} video files")

        for filename, video_path in tqdm(video_files, desc="Processing videos"):
            emotion = self.parse_filename(filename)
            if emotion == 'unknown':
                continue
            faces = self.extract_faces_from_video(video_path)
            if len(faces) == 0:
                continue
            audio_feat = self.extract_audio_features(video_path)
            video_features.append(faces)
            audio_features.append(audio_feat)
            labels.append(emotion)
        return video_features, audio_features, labels

    def preprocess_video_features(self, video_features, max_frames=30):
        processed_features = []
        for faces in video_features:
            if len(faces) > max_frames:
                faces = faces[:max_frames]
            elif len(faces) < max_frames:
                padding = np.zeros((max_frames - len(faces), 48, 48))
                faces = np.concatenate([faces, padding])
            faces = np.expand_dims(faces, axis=-1) / 255.0
            processed_features.append(faces)
        return np.array(processed_features)

    def build_model(self, video_input_shape, audio_input_shape, num_classes):
        # Video branch
        video_input = Input(shape=video_input_shape, name='video_input')
        x = tf.keras.layers.TimeDistributed(Conv2D(32, (3, 3), activation='relu'))(video_input)
        x = tf.keras.layers.TimeDistributed(BatchNormalization())(x)
        x = tf.keras.layers.TimeDistributed(MaxPooling2D(2, 2))(x)

        x = tf.keras.layers.TimeDistributed(Conv2D(64, (3, 3), activation='relu'))(x)
        x = tf.keras.layers.TimeDistributed(BatchNormalization())(x)
        x = tf.keras.layers.TimeDistributed(MaxPooling2D(2, 2))(x)

        x = tf.keras.layers.TimeDistributed(Conv2D(128, (3, 3), activation='relu'))(x)
        x = tf.keras.layers.TimeDistributed(BatchNormalization())(x)
        x = tf.keras.layers.TimeDistributed(GlobalAveragePooling2D())(x)
        x = tf.keras.layers.TimeDistributed(Dropout(0.5))(x)

        x = LSTM(128, return_sequences=True)(x)
        x = Dropout(0.5)(x)
        x = LSTM(64)(x)
        x = Dropout(0.5)(x)
        video_features = Dense(64, activation='relu')(x)

        # Audio branch
        audio_input = Input(shape=audio_input_shape, name='audio_input')
        y = BatchNormalization()(audio_input)
        y = Dense(128, activation='relu')(y)
        y = Dropout(0.5)(y)
        y = Dense(64, activation='relu')(y)
        y = Dropout(0.5)(y)
        audio_features = Dense(32, activation='relu')(y)

        # Fusion
        combined = Concatenate()([video_features, audio_features])
        z = Dense(128, activation='relu')(combined)
        z = Dropout(0.5)(z)
        z = Dense(64, activation='relu')(z)
        z = Dropout(0.5)(z)
        output = Dense(num_classes, activation='softmax', name='emotion_output')(z)

        model = Model(inputs=[video_input, audio_input], outputs=output)
        return model

    def train_model(self, save_path='multimodal_emotion_model.h5'):
        print("Current working directory:", os.getcwd())
        print("Loading data...")
        video_features, audio_features, labels = self.load_data()
        if len(video_features) == 0:
            print("No data loaded! Check dataset path.")
            return None
        labels_encoded = self.label_encoder.fit_transform(labels)
        num_classes = len(self.label_encoder.classes_)
        video_features = self.preprocess_video_features(video_features)
        audio_features = np.array(audio_features)
        labels_categorical = tf.keras.utils.to_categorical(labels_encoded, num_classes)
        Xv_train, Xv_test, Xa_train, Xa_test, y_train, y_test = train_test_split(
            video_features, audio_features, labels_categorical,
            test_size=0.2, random_state=42, stratify=labels_encoded
        )
        np.savez_compressed(
            'preprocessed_ravdess_data.npz',
            X_video_train=Xv_train, X_video_test=Xv_test,
            X_audio_train=Xa_train, X_audio_test=Xa_test,
            y_train=y_train, y_test=y_test
        )
        print("Data saved to preprocessed_ravdess_data.npz")
        model = self.build_model(
            video_input_shape=Xv_train.shape[1:],
            audio_input_shape=Xa_train.shape[1:],
            num_classes=num_classes
        )
        model.compile(optimizer=Adam(learning_rate=0.001),
                      loss='categorical_crossentropy',
                      metrics=['accuracy'])
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7)
        ]
        history = model.fit(
            [Xv_train, Xa_train], y_train,
            validation_data=([Xv_test, Xa_test], y_test),
            epochs=50, batch_size=16, callbacks=callbacks, verbose=1
        )
        plt.figure(figsize=(8,5))
        plt.plot(history.history['accuracy'], label='Training Accuracy')
        plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
        plt.title("Model Accuracy over Epochs")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("accuracy_curve.png")
        plt.show()
        plt.figure(figsize=(8,5))
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title("Model Loss over Epochs")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("loss_curve.png")
        plt.show()
        model.save(save_path)
        print(f"Model saved to {save_path}")
        return model, history


    def predict_emotion(self, video_path, model_path='multimodal_emotion_model.h5'):
        model = tf.keras.models.load_model(model_path)
        emotion_classes = ['angry', 'calm', 'disgust', 'fearful',
                           'happy', 'neutral', 'sad', 'surprised']
        faces = self.extract_faces_from_video(video_path)
        audio_feat = self.extract_audio_features(video_path)

        if len(faces) == 0:
            return "No face detected in video"

        faces = self.preprocess_video_features([faces])[0]
        faces = np.expand_dims(faces, axis=0)
        audio_feat = np.expand_dims(audio_feat, axis=0)

        prediction = model.predict([faces, audio_feat])
        predicted_class = np.argmax(prediction, axis=1)[0]
        emotion = emotion_classes[predicted_class]
        confidence = np.max(prediction)

        return {
            'emotion': emotion,
            'confidence': confidence,
            'all_probabilities': {
                emotion_classes[i]: prediction[0][i] for i in range(len(emotion_classes))
            }
        }   
class EmotionRecognizer:
    def __init__(self, model_path, encoder_path):
        self.model = tf.keras.models.load_model(model_path)
        self.encoder = joblib.load(encoder_path)
    def extract_audio_features(self, video_path):
        try:
            temp_audio = "temp_audio.wav"
            ffmpeg_path = ffmpeg.get_ffmpeg_exe()
            command = [
                ffmpeg_path,
                "-i", video_path,
                "-vn",
                "-acodec", "pcm_s16le",
                "-ar", "22050",
                "-ac", "1",
                temp_audio,
                "-y",
                "-loglevel", "quiet"
                ]
            subprocess.run(command, check=True)
            audio, sr = librosa.load(temp_audio, sr=22050)
            mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
            chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
            spectral_contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)
            tonnetz = librosa.feature.tonnetz(y=audio, sr=sr)
            features = np.concatenate([
                np.mean(mfccs, axis=1),
                np.mean(chroma, axis=1),
                np.mean(spectral_contrast, axis=1),
                np.mean(tonnetz, axis=1)
                ])
            if os.path.exists(temp_audio):
                os.remove(temp_audio)
                return features.reshape(1, -1)
        except Exception as e:
            print(f"❌ Error extracting audio features from {video_path}: {e}")
            return np.zeros((1, 33))
    def predict_emotion(self, video_path):
        features = self.extract_audio_features(video_path)
        prediction = self.model.predict(features)
        predicted_class = np.argmax(prediction, axis=1)
        emotion = self.encoder.inverse_transform(predicted_class)[0]
        print(f"🎭 Predicted Emotion for {video_path}: {emotion}")
        return emotion
