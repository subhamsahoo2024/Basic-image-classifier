# AI Image Classifier 📷

This project is a web-based image classifier built with Streamlit and TensorFlow. It uses the pre-trained MobileNetV2 architecture (trained on ImageNet) to classify uploaded images into their most likely categories.

## Features

- **Instant Classification**: Quickly identifies objects in images using MobileNetV2.
- **Top 3 Predictions**: Displays the top 3 most probable classes with their confidence scores.
- **User-Friendly Interface**: Simple drag-and-drop image upload.
- **Optimized Performance**: Caches the model resource for faster subsequent inferences.

## Tech Stack

- **Python 3.12+**
- **Streamlit**: For the web interface.
- **TensorFlow**: For loading and running the deep learning model.
- **OpenCV**: For image resizing and preprocessing.
- **Pillow (PIL)**: For image file handling.

## Installation

1.  **Clone the repository**:
    ```bash
    git clone <repository-url>
    cd project3
    ```

2.  **Install dependencies**:
    Using `uv`:
    ```bash
    uv sync
    ```

    Using `pip`:
    ```bash
    pip install streamlit tensorflow opencv-python
    ```

## Usage

Run the Streamlit application:

```bash
streamlit run main.py
```

The app will launch in your default web browser. Upload a `.jpg`, `.jpeg`, or `.png` image to see the classification results.
