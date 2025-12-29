import streamlit as st
import numpy as np
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
import tensorflow as tf
import keras

# 🔥 Keras 3 compatible loading of SavedModel
embedding_layer = keras.layers.TFSMLayer(
    "food_embedding_model_tf",
    call_endpoint="serve"
)

model = tf.keras.Sequential([embedding_layer])

# Load embedding database
image_embeddings = normalize(np.load("food_embeddings.npy"))
image_paths = np.load("food_image_paths.npy")
embeddings = image_embeddings

st.title("🍽️ Food Image Recommendation System")

uploaded_file = st.file_uploader(
    "Upload a food image",
    type=["jpg", "jpeg", "png"]
)

def preprocess_image(img):
    img = img.resize((224, 224))
    img = np.array(img) / 255.0
    return np.expand_dims(img, axis=0)

def preprocess_image(img):
    img = img.resize((224, 224))
    img = np.array(img) / 255.0
    return np.expand_dims(img, axis=0)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Query Image", width=250)

    img_input = preprocess_image(image)
    query_emb = model.predict(img_input)
    query_emb = normalize(query_emb)

    similarities = cosine_similarity(query_emb, embeddings)[0]
    top_indices = similarities.argsort()[-5:][::-1]

    st.subheader("🔍 Recommended Similar Foods")

    cols = st.columns(5)
    for col, idx in zip(cols, top_indices):
        col.image(image_paths[idx], width=150)

