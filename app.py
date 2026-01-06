import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf

# ---------------- Load model and class mapping ----------------
@st.cache_resource
def load_model_and_classes():
    # Load the trained model
    model = tf.keras.models.load_model("final_model.keras")  # Correct path to model
    
    # Directly use class indices (modify this based on your dataset)
    class_indices = {'Organic': 0, 'Recyclable': 1}  # Modify as needed (this is just an example)
    
    # Invert the mapping: index -> class name
    idx_to_class = {v: k for k, v in class_indices.items()}
    
    return model, idx_to_class

# Load model and class mapping
model, idx_to_class = load_model_and_classes()

# -------------- Image Preprocessing --------------
def preprocess(img: Image.Image):
    img = img.resize((224, 224))  # Resize to match model input
    img = np.array(img) / 255.0   # Normalize pixel values
    return np.expand_dims(img, axis=0)  # Add batch dimension

# -------------- Streamlit UI ----------------
st.title("Organic / Inorganic / Recyclable Classifier")

# Use this to upload the image
uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

# Create a container to hold the image and prediction output
with st.container():
    if uploaded is not None:
        # Open and display the uploaded image
        img = Image.open(uploaded).convert("RGB")
        
        # Center the image display in the middle of the page
        st.image(img, width=300, use_column_width=True)

        # Create a button to trigger prediction
        if st.button("Predict"):
            # Preprocess the image and make prediction
            img_arr = preprocess(img)
            preds = model.predict(img_arr)[0]  # Get the probabilities for both classes
            
            # Get predicted class index (the class with the highest probability)
            class_idx = np.argmax(preds)
            class_name = idx_to_class[class_idx]  # Map index to class name
            
            # Display prediction result
            st.success(f"Predicted Class: **{class_name}**")

