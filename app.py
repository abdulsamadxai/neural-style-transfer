"""Simple Streamlit interface. Run:  streamlit run app.py

All the real work is in style_transfer.py - this file only collects
the photo/painting and settings, then shows and downloads the result.
"""
import io
import os
import tempfile

import numpy as np
import streamlit as st
from PIL import Image

# NOTE: style_transfer (TensorFlow) is imported only when the button is
# pressed, so simply opening/uploading does not load the heavy network.
st.title("Neural Style Transfer")
st.write("Upload a photo, pick a painting style, and the network repaints "
         "your photo in that style (TensorFlow/Keras VGG19 + gradient descent).")

PRESETS = {
    "Van Gogh - Starry Night Over the Rhone": "images/style-van-gogh.jpg",
    "Hokusai - The Great Wave": "images/style-hokusai.jpg",
    "Monet - Water Lilies": "images/style-monet.jpg",
}

photo = st.file_uploader("1. Your photo", type=["jpg", "jpeg", "png"])
preset = st.selectbox("2. Painting style", list(PRESETS))
size = st.select_slider("Image size (192 is faster on free CPU)", [192, 256], 192)
steps = st.slider("Gradient-descent steps", 50, 400, 150, 50)
style_weight = st.select_slider(
    "Style strength", [0.001, 0.003, 0.01, 0.03, 0.1], 0.01)

if photo is not None:
    st.image(photo, caption="Your photo", width=350)

if st.button("Create artwork", disabled=photo is None):
    from style_transfer import load_image, resize_to, run_style_transfer

    # Save the upload to a temp file so load_image() can read it with OpenCV.
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        f.write(photo.getvalue())
        upload_path = f.name
    content = load_image(upload_path, size)
    os.unlink(upload_path)
    style = resize_to(load_image(PRESETS[preset], size), content.shape)

    bar = st.progress(0.0, text="Optimising image...")
    result = run_style_transfer(
        content, style, steps=steps, style_weight=style_weight,
        progress=lambda s, total, loss: bar.progress(
            s / total, text=f"Step {s}/{total} - loss {loss:.0f}")
        if s % 10 == 0 or s == total else None)
    bar.progress(1.0, text="Done")

    result_image = Image.fromarray(
        (np.clip(result, 0, 1) * 255).astype(np.uint8))
    st.image(result_image, caption="Result")
    buffer = io.BytesIO()
    result_image.save(buffer, format="JPEG", quality=92)
    st.download_button("Download result", buffer.getvalue(),
                       file_name="styled-result.jpg", mime="image/jpeg")
