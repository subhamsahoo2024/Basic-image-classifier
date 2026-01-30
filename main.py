import cv2
import numpy as np
import streamlit as st
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions
)
from PIL import Image

def load_model():
    model=MobileNetV2(weights='imagenet')
    return model

def prepocess_image(image):
    img=np.array(image)
    img=cv2.resize(img,(224,224))
    img=preprocess_input(img)
    img=np.expand_dims(img,axis=0)
    return img

def classify_image(model,image):
    try:
        processed_image=prepocess_image(image)
        predictions=model.predict(processed_image)
        decoded_predictions=decode_predictions(predictions,top=3)[0]
        return decoded_predictions
    except Exception as e:
        st.error(f"Error in classification:{str(e)}")
        return None

def main():
    st.set_page_config(page_title="Image Classifier",layout="centered",page_icon="📷")
    st.title("AI Image Classifier")
    st.write("upload an image and let the AI classify it for you!")
    @st.cache_resource
    def load_cached_model():
        return load_model()
    
    model=load_cached_model()
    uploaded_file=st.file_uploader("Choose an image...",type=["jpg","jpeg","png"])

    if uploaded_file :
        image=st.image(uploaded_file,caption="Uploaded Image",use_container_width=True)
        btn=st.button("Classify Image")
        if btn:
            with st.spinner("Classifying..."):
                image_pil=Image.open(uploaded_file).convert("RGB")
                predictions=classify_image(model,image_pil)
                if predictions:
                    st.subheader("Prediction:")
                    for i,pred in enumerate(predictions):
                        st.write(f"{i+1}. {pred[1]} : {pred[2]*100:.2f}%")


if __name__ == "__main__":
    main()
