import streamlit as st
import tempfile
import cv2
import numpy as np
import os
from ravdess_emotion_recognizer import RAVDESSEmotionRecognizer

# ==============================
# PAGE CONFIG
# ==============================
st.set_page_config(
    page_title="🎭 Emotion Recognition App",
    layout="centered",
    page_icon="🎬"
)

st.title("🎬 Multimodal Sentiment Recognition")
st.markdown("""
Upload a short **video** — the app will analyze both **audio and facial cues** 
to predict the conveyed emotion.
""")

# ==============================
# SETUP
# ==============================
dataset_path = "C:/Users/rajv8/OneDrive/Documents/MCA AI-ML/Minor Project/project dataset"
model_path = "C:/Users/rajv8/OneDrive/Documents/MCA AI-ML/Minor Project/ravdess_multimodal_model.h5"
recognizer = RAVDESSEmotionRecognizer(dataset_path)

# ==============================
# FILE UPLOAD
# ==============================
uploaded_file = st.file_uploader("📤 Upload a video file (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_video:
        temp_video.write(uploaded_file.read())
        temp_path = temp_video.name

    st.video(temp_path)

    if st.button("🎯 Predict Emotion"):
        with st.spinner("Analyzing video... Please wait ⏳"):
            result = recognizer.predict_emotion(temp_path, model_path=model_path)

        # ==============================
        # DISPLAY RESULTS
        # ==============================
        if isinstance(result, dict):
            emotion = result["emotion"].capitalize()
            confidence = result["confidence"] * 100

            st.success(f"**Predicted Emotion:** {emotion}")
            st.metric(label="Confidence", value=f"{confidence:.2f}%")

            st.markdown("### 🔍 Emotion Probabilities")
            for emo, prob in result["all_probabilities"].items():
                st.write(f"**{emo.capitalize()}** → {prob*100:.2f}%")

            # ==============================
            # Overlay Emotion Text on Video (Fixed)
            # ==============================
            st.markdown("### 🎞️ Emotion Overlay Preview")

            cap = cv2.VideoCapture(temp_path)
            ret, frame = cap.read()
            if not ret:
                st.error("⚠️ Could not read the video file.")
            else:
                height, width = frame.shape[:2]
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out_path = os.path.join(os.path.dirname(temp_path), "overlay_output.mp4")
                out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

                # Rewind to first frame
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

                # Define emotion color map
                color_map = {
                    "Angry": (0, 0, 255),
                    "Sad": (255, 0, 0),
                    "Happy": (0, 255, 255),
                    "Fearful": (128, 0, 128),
                    "Calm": (255, 255, 255),
                    "Neutral": (200, 200, 200),
                    "Disgust": (0, 128, 0),
                    "Surprised": (0, 255, 0)
                }
                color = color_map.get(emotion, (0, 255, 0))

                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    if len(frame.shape) == 2:
                        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

                    # Draw emotion overlay
                    cv2.putText(frame, f"{emotion} ({confidence:.1f}%)",
                                (30, 60), cv2.FONT_HERSHEY_SIMPLEX,
                                1.5, color, 3, cv2.LINE_AA)

                    out.write(frame)

                cap.release()
                out.release()
                cv2.destroyAllWindows()

                st.video(out_path)

            # ==============================
            # Show Extracted Face Frames
            # ==============================
            st.markdown("### 🧩 Sample Detected Face Frames")
            faces = recognizer.extract_faces_from_video(temp_path, max_frames=5)
            if len(faces) > 0:
                cols = st.columns(len(faces))
                for i, face in enumerate(faces):
                    cols[i].image(face, caption=f"Frame {i+1}", width=100)
            else:
                st.info("No faces detected for preview.")

        else:
            st.error(f"⚠️ Prediction failed: {result}")

        # Clean up only after display
        os.remove(temp_path)

