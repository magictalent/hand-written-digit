import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image, ImageOps
import cv2

# Load trained model
model = load_model("models/mnist_cnn.h5")

st.title("🖊️ Multi-Digit Recognition (MNIST)")
st.write("Upload an image containing multiple digits to recognize the number sequence.")

uploaded_file = st.file_uploader("Choose an image...", type=["png","jpg","jpeg"])

if uploaded_file is not None:
    # Convert to grayscale
    image = Image.open(uploaded_file).convert("L")
    image_np = np.array(image)

    # Invert and threshold
    _, thresh = cv2.threshold(255 - image_np, 128, 255, cv2.THRESH_BINARY)

    # Find contours for each digit
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    digits = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        digit_img = thresh[y:y+h, x:x+w]
        digit_img = cv2.resize(digit_img, (28,28))
        digits.append((x, digit_img))

    if digits:
        # Sort digits left-to-right
        digits = sorted(digits, key=lambda d: d[0])

        number = ""
        for _, digit_img in digits:
            digit_arr = digit_img.reshape(1,28,28,1) / 255.0
            pred = model.predict(digit_arr)
            number += str(np.argmax(pred))

        st.image(image, caption="Uploaded Image", width=300)
        st.write(f"### 🔮 Recognized Number Sequence: **{number}**")
    else:
        st.write("⚠️ No digits detected. Make sure digits are clear and separated.")
