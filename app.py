import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras import datasets
import matplotlib.pyplot as plt
from PIL import Image
import cv2

# Page config
st.set_page_config(page_title="MNIST Digit Recognition", layout="wide")

st.title("🎯 Handwritten Digit Recognition Dashboard")
st.markdown("---")

# Load model
@st.cache_resource
def load_model():
    try:
        model = tf.keras.models.load_model('digit_model.h5')
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

# Load test data
@st.cache_resource
def load_data():
    (_, _), (test_images, test_labels) = datasets.mnist.load_data()
    test_images = test_images / 255.0
    return test_images, test_labels

model = load_model()
test_images, test_labels = load_data()

if model is None:
    st.error("Could not load the trained model. Please make sure 'digit_model.h5' exists in the workspace.")
    st.stop()

# Sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Select a page:", ["📊 Dashboard", "🎨 Predict", "📈 Model Info"])

# Dashboard page
if page == "📊 Dashboard":
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Evaluate on test set
        test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=0)
        st.metric("Test Accuracy", f"{test_acc*100:.2f}%")
    
    with col2:
        st.metric("Test Loss", f"{test_loss:.4f}")
    
    with col3:
        st.metric("Test Samples", len(test_images))
    
    st.markdown("---")
    
    # Sample predictions
    st.subheader("Sample Predictions")
    num_samples = st.slider("Number of samples to display:", 1, 10, 5)
    
    indices = np.random.choice(len(test_images), num_samples, replace=False)
    
    cols = st.columns(num_samples)
    for idx, col in enumerate(cols):
        with col:
            sample_idx = indices[idx]
            img = test_images[sample_idx]
            true_label = test_labels[sample_idx]
            pred = model.predict(np.expand_dims(img, 0), verbose=0)
            pred_label = np.argmax(pred)
            confidence = np.max(pred) * 100
            
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(img, cmap='gray')
            ax.set_title(f"True: {true_label}\nPred: {pred_label}\nConf: {confidence:.1f}%", fontsize=10)
            ax.axis('off')
            st.pyplot(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Confusion matrix / accuracy by digit
    st.subheader("Model Performance by Digit")
    predictions = model.predict(test_images, verbose=0)
    pred_labels = np.argmax(predictions, axis=1)
    
    accuracy_by_digit = []
    for digit in range(10):
        mask = test_labels == digit
        if np.sum(mask) > 0:
            acc = np.mean(pred_labels[mask] == test_labels[mask])
            accuracy_by_digit.append(acc)
        else:
            accuracy_by_digit.append(0)
    
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(range(10), accuracy_by_digit, color='steelblue')
    ax.set_xlabel('Digit')
    ax.set_ylabel('Accuracy')
    ax.set_title('Accuracy per Digit')
    ax.set_xticks(range(10))
    st.pyplot(fig, use_container_width=True)

# Predict page
elif page == "🎨 Predict":
    st.subheader("Make a Prediction")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Option 1: Upload an image**")
        uploaded_file = st.file_uploader("Choose an image...", type=['jpg', 'png', 'jpeg'])
        
        if uploaded_file is not None:
            img = Image.open(uploaded_file).convert('L')
            img_array = np.array(img)
            
            # Resize to 28x28
            img_resized = cv2.resize(img_array, (28, 28))
            
            # Normalize
            img_normalized = img_resized / 255.0
            
            # Predict
            pred = model.predict(np.expand_dims(img_normalized, 0), verbose=0)
            pred_label = np.argmax(pred)
            confidence = np.max(pred) * 100
            
            col_img, col_result = st.columns(2)
            with col_img:
                fig, ax = plt.subplots(figsize=(4, 4))
                ax.imshow(img_resized, cmap='gray')
                ax.set_title("Uploaded Image (28x28)")
                ax.axis('off')
                st.pyplot(fig, use_container_width=True)
            
            with col_result:
                st.write(f"**Predicted Digit:** {pred_label}")
                st.write(f"**Confidence:** {confidence:.2f}%")
                
                # Show probabilities
                fig, ax = plt.subplots(figsize=(5, 3))
                ax.barh(range(10), pred[0], color='teal')
                ax.set_xlabel('Probability')
                ax.set_ylabel('Digit')
                ax.set_title('Prediction Probabilities')
                ax.set_yticks(range(10))
                st.pyplot(fig, use_container_width=True)
    
    with col2:
        st.write("**Option 2: Test with random sample**")
        if st.button("Show Random Test Sample"):
            idx = np.random.randint(0, len(test_images))
            img = test_images[idx]
            true_label = test_labels[idx]
            pred = model.predict(np.expand_dims(img, 0), verbose=0)
            pred_label = np.argmax(pred)
            confidence = np.max(pred) * 100
            
            col_img, col_result = st.columns(2)
            with col_img:
                fig, ax = plt.subplots(figsize=(4, 4))
                ax.imshow(img, cmap='gray')
                ax.set_title(f"True Digit: {true_label}")
                ax.axis('off')
                st.pyplot(fig, use_container_width=True)
            
            with col_result:
                st.write(f"**Predicted Digit:** {pred_label}")
                st.write(f"**Confidence:** {confidence:.2f}%")
                if pred_label == true_label:
                    st.success("✅ Correct!")
                else:
                    st.error(f"❌ Incorrect! (Expected: {true_label})")
                
                fig, ax = plt.subplots(figsize=(5, 3))
                ax.barh(range(10), pred[0], color='teal')
                ax.set_xlabel('Probability')
                ax.set_ylabel('Digit')
                ax.set_title('Prediction Probabilities')
                ax.set_yticks(range(10))
                st.pyplot(fig, use_container_width=True)

# Model Info page
elif page == "📈 Model Info":
    st.subheader("Model Architecture")
    
    st.write("""
    ### CNN Architecture:
    1. **Conv2D Layer 1**: 32 filters, (3,3) kernel, ReLU activation
    2. **MaxPooling2D Layer 1**: (2,2) pool size
    3. **Conv2D Layer 2**: 64 filters, (3,3) kernel, ReLU activation
    4. **MaxPooling2D Layer 2**: (2,2) pool size
    5. **Flatten Layer**: Flattens the 3D output to 1D
    6. **Dense Layer 1**: 64 units, ReLU activation
    7. **Dense Layer 2**: 10 units, Softmax activation (output layer)
    """)
    
    st.markdown("---")
    st.write("### Model Summary:")
    
    # Display model summary
    summary_lines = []
    model.summary(print_fn=lambda x: summary_lines.append(x))
    summary_text = '\n'.join(summary_lines)
    st.code(summary_text)
    
    st.markdown("---")
    st.write("### Training Details:")
    st.write("""
    - **Dataset**: MNIST (60,000 training samples, 10,000 test samples)
    - **Input Shape**: 28x28 grayscale images
    - **Output Classes**: 10 (digits 0-9)
    - **Optimizer**: Adam
    - **Loss Function**: Sparse Categorical Crossentropy
    - **Metric**: Accuracy
    - **Epochs**: 5
    - **Batch Size**: 32 (default)
    """)
