# 🍽️ Food Image Similarity & Recommendation System

An AI-powered food image similarity search and recommendation system that retrieves visually similar food images using deep learning–based embeddings trained with a **Triplet Network**.

This project allows a user to upload a food image and automatically finds visually similar food items from a large dataset. Instead of relying on labels or text descriptions, the system understands **visual patterns such as shape, texture, and color** to determine similarity.

---

## 🧩 Problem Statement

Traditional food recommendation systems rely on text labels or manual tagging, which can be inconsistent and subjective. Visually similar foods (e.g., different types of curries or desserts) may look alike even if their names differ.

This project solves that problem by:
- Learning **visual similarity directly from images**
- Representing each image as a compact numerical vector (embedding)
- Comparing images using mathematical similarity rather than text labels

---

## ⚙️ How the System Works

1. **Image Embedding Generation**  
   Each food image is passed through a deep neural network trained using **Triplet Loss**.  
   The network maps images into a **256-dimensional embedding space**, where visually similar images lie close together.

2. **Similarity Search**  
   When a user uploads a query image:
   - Its embedding is computed
   - Cosine similarity is calculated against precomputed embeddings of the dataset
   - The most visually similar images are ranked and returned

3. **Interactive Web Interface**  
   A **Streamlit-based frontend** allows users to upload images and view recommended results instantly.

---

## 📸 Application Screenshots

<p align="center">
  <img src="assets/app_screenshot.png" width="300"/>
  <img src="assets/app_screenshot_1.png" width="300"/>
</p>

> Upload a food image and instantly get visually similar food recommendations.

---

## 🚀 Features
- 🔍 Deep learning–based image similarity search  
- 🧠 Triplet Network for robust visual representation learning  
- 📐 Cosine similarity–based ranking mechanism  
- 🖼️ Interactive Streamlit web application  
- ⚡ Real-time inference using precomputed embeddings  

---

## 🧠 Model Architecture

- **Backbone Network:** VGG16 (pretrained on ImageNet)
- **Training Strategy:** Triplet Loss (Anchor, Positive, Negative samples)
- **Embedding Size:** 256 dimensions
- **Similarity Metric:** Cosine Similarity

The model is trained to minimize the distance between visually similar food images while maximizing the distance between dissimilar ones.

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
├── app.py                       # Streamlit application
├── fix_path.py                  # Path handling utility
├── requirements.txt
│
├── food_embedding_model_tf/     # Trained embedding model (Git LFS)
├── food_embeddings.npy          # Precomputed embeddings (Git LFS)
├── food_image_paths.npy
│
├── food_data/                   # Food image dataset (Git LFS)
├── assets/                      # Screenshots used in README
└── triplet_image_similarity.ipynb


## 🛠️ Installation & Setup

### Prerequisites
- Python 3.9+
- Git
- Git LFS

### Install Git LFS
```bash
git lfs install
