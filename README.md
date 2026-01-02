# 🍽️ Food Image Similarity & Recommendation System

An AI-powered food image similarity search and recommendation system that retrieves visually similar food images using deep learning–based embeddings trained with a **Triplet Network**.

---

## 📸 Application Screenshots

<p align="center">
  <img src="assets/app_screenshot.png" width="300"/>
  <img src="assets/app_screenshot_1.png" width="300"/>
</p>

> Upload a food image and instantly get visually similar food recommendations.

---

## 🚀 Features
- 🔍 Image similarity search using deep feature embeddings  
- 🧠 Triplet Network trained for visual similarity learning  
- 📐 Cosine similarity–based recommendation ranking  
- 🖼️ Streamlit web app for image upload and visualization  
- ⚡ Fast, real-time inference  

---

## 🧠 Model Architecture
- Backbone: **VGG16 (pretrained on ImageNet)**
- Training Strategy: **Triplet Loss**
- Output: **256-dimensional normalized embeddings**
- Similarity Metric: **Cosine Similarity**

---

## 🧰 Tech Stack
- Python  
- TensorFlow / Keras  
- Scikit-learn  
- NumPy  
- Streamlit  
- PIL / OpenCV  

---

## 📂 Project Structure
```text
food-image-similarity-search/
│
├── app.py
├── fix_path.py
├── requirements.txt
│
├── food_embedding_model_tf/     # Trained model (Git LFS)
├── food_embeddings.npy          # Embeddings (Git LFS)
├── food_image_paths.npy
│
├── food_data/                   # Dataset (Git LFS)
├── assets/                      # Screenshots
└── triplet_image_similarity.ipynb


## 🛠️ Installation & Setup

### Prerequisites
- Python 3.9+
- Git
- Git LFS

### Install Git LFS
```bash
git lfs install
