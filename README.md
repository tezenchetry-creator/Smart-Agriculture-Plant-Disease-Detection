# 🌿Smart Agriculture-Plant Disease Detection Using leaf Image processing
### Plant Leaf Disease Classification Using Image Processing and Deep Learning

---

## 1. Project Overview

Plant diseases are a major challenge in agriculture because they can affect crop quality, reduce productivity and cause significant economic losses. Identifying diseases at an early stage can help farmers take appropriate preventive measures and protect their crops.

The **Plant Disease Detection System** is a Python-based application developed to identify possible plant diseases from images of plant leaves.

The project uses image processing techniques and a deep learning model based on MobileNetV2 to classify leaf images into different plant disease categories.

The application provides an interactive interface where users can upload one or multiple leaf images, view the predicted plant species and possible disease, check prediction confidence scores, and download analysis reports.

The main objective is to develop an accessible system that demonstrates how computer vision and deep learning can be applied to agricultural problems.

---
## Application Screenshots

### Main Dashboard

![Application Dashboard](screenshots/dashboard.png)

### Disease Detection Results

![Disease Detection Results 1](screenshots/detection-results.png)

![Disease Detection Results 2](screenshots/detection-results2.png)
## 2. Project Objectives

The major objectives of this project are:

- To develop a system that can identify possible plant diseases from leaf images.
- To apply image processing techniques for analysing digital leaf images.
- To implement a deep learning model for image classification.
- To classify images into 38 different plant disease classes.
- To display prediction results with confidence percentages.
- To support multiple image uploads in a single session.
- To provide basic information and prevention recommendations for identified conditions.
- To generate downloadable PDF and CSV analysis reports.
- To develop a user-friendly web interface using Streamlit.

---

## 3. Key Features

### 3.1 Multiple Image Upload
Users can upload multiple leaf photographs in JPG, JPEG and PNG formats.

### 3.2 Plant Disease Classification
The trained model analyses uploaded images and predicts the corresponding plant and possible disease category.

### 3.3 Confidence Score
Each prediction includes a confidence percentage indicating the model's confidence in its classification.

### 3.4 Top Three Predictions
The application displays the three highest-scoring predictions for each uploaded image.

### 3.5 Disease Information
The system provides a basic description of the predicted condition.

### 3.6 Prevention Recommendations
Users receive general prevention suggestions based on the predicted disease category.

### 3.7 PDF Report Generation
The application generates downloadable PDF reports containing uploaded images, prediction results, confidence scores and prevention information.

### 3.8 CSV Report Generation
Users can download prediction results in CSV format for record-keeping and further analysis.

### 3.9 Interactive Web Interface
The application uses Streamlit to provide a simple and interactive interface without requiring users to interact with Python code directly.

---

## 4. Technologies and Tools Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow | Deep learning framework |
| Keras | Building and training the classification model |
| MobileNetV2 | Pre-trained image classification architecture |
| OpenCV | Image processing operations |
| NumPy | Numerical and array operations |
| Pandas | Data handling |
| Matplotlib | Image and data visualisation |
| Pillow | Image loading and manipulation |
| Streamlit | Web application development |
| ReportLab | PDF report generation |
| Scikit-learn | Machine learning utilities |

**Development Environment:** Visual Studio Code  
**Operating System:** Windows 11

---

## 5. Dataset Description

The project uses the **PlantVillage dataset**, a publicly available dataset containing images of healthy and diseased plant leaves.

The dataset used in this project contains approximately:

- Total images: 54,306
- Number of classes: 38
- Training and validation split: 80% and 20%

The dataset contains several plant categories, including:

- Apple
- Blueberry
- Cherry
- Corn
- Grape
- Peach
- Pepper
- Potato
- Raspberry
- Soybean
- Squash
- Strawberry
- Tomato

Each class represents a particular plant and its corresponding condition.

The dataset is organised into separate folders according to class labels, allowing the model to learn the relationship between leaf images and their categories.

**Note:** The dataset is not included in this GitHub repository because of its large size.

---

## 6. Image Processing

Image processing is an important part of computer vision. It involves applying different operations to digital images to improve or analyse their visual information.

The project includes several image processing operations and experiments.

### 6.1 Image Loading
Images are loaded using OpenCV and Pillow for further processing.

### 6.2 Image Resizing
Images are resized to a fixed resolution of 128 × 128 pixels before being passed to the trained classification model.

This ensures that all input images have a consistent size.

### 6.3 Image Smoothing
Gaussian blur and median filtering are implemented to explore noise reduction and image smoothing.

### 6.4 Image Segmentation
Colour-based segmentation using the HSV colour space is implemented to explore the separation of leaf regions from the background.

Morphological operations such as opening and closing are also used in the segmentation experiments.

### 6.5 Feature Extraction
The project includes experiments involving:

- Colour features
- Texture features
- Image entropy
- Laplacian variance

These operations help analyse different characteristics of leaf images.

---

## 7. Deep Learning Model

The project uses **MobileNetV2**, a convolutional neural network architecture designed for efficient image classification.

MobileNetV2 is suitable for applications where computational resources are limited.

### 7.1 Transfer Learning

Instead of training an entire neural network from the beginning, the project uses transfer learning.

A pre-trained MobileNetV2 model is used as the base network. Its original classification layer is replaced with a new classification head designed for the 38 plant disease classes.

The base network is initially frozen during training.

### 7.2 Model Architecture

The classification model consists of:

1. Input Layer
2. Image Rescaling
3. MobileNetV2 Feature Extraction
4. Global Average Pooling
5. Dropout Layer
6. Dense Classification Layer
7. Softmax Output Layer

### 7.3 Data Augmentation

Data augmentation is used during training to introduce variations into the training images.

The implemented operations include:

- Random horizontal flipping
- Random rotation
- Random zoom

These operations help the model learn from different image variations.

### 7.4 Training Configuration

| Parameter | Value |
|---|---|
| Model | MobileNetV2 |
| Input Resolution | 128 × 128 |
| Number of Classes | 38 |
| Batch Size | 16 |
| Epochs | 8 |
| Validation Split | 20% |
| Data Augmentation | Enabled |
| Optimisation | Transfer Learning |

The trained model is saved in Keras format for later use by the application.

---

## 8. Model Performance

After training, the model achieved the following results:

| Performance Metric | Result |
|---|---:|
| Training Accuracy | 94.24% |
| Validation Accuracy | 91.17% |
| Total Classes | 38 |
| Total Dataset Images | 54,306 |

The model achieved a validation accuracy of **91.17%**.

These results indicate that the model learned to distinguish between the different categories in the dataset.

However, validation accuracy does not guarantee the same performance on real-world photographs. Further testing with independent images is necessary to evaluate its generalisation ability.

---

## 9. System Workflow

The application follows this general workflow:

1. The user opens the web application.
2. The user uploads one or multiple plant leaf images.
3. The application loads and prepares each image.
4. The image is resized to 128 × 128 pixels.
5. The processed image is passed to the trained MobileNetV2 model.
6. The model generates classification scores.
7. The application selects the three highest-scoring classes.
8. The predicted plant, disease and confidence score are displayed.
9. Disease information and prevention recommendations are provided.
10. The user can download the results as PDF or CSV reports.

---

## 10. Project Structure

The project is organised into different folders to maintain a clear separation between the application, model, dataset and supporting scripts.

```text
Plant-Disease-Detection/
│
├── app.py
│
├── requirements.txt
│
├── .gitignore
│
├── data/
│
├── models/
│   ├── plant_disease_model.keras
│   └── class_names.json
│
├── src/
│   ├── image_processing.py
│   ├── segmentation.py
│   ├── feature_extraction.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── predict.py
│
├── samples/
│
└── outputs/
```

### Important Files

- **app.py:** Main Streamlit application.
- **train_model.py:** Script used to train the classification model.
- **evaluate_model.py:** Script used for model evaluation.
- **predict.py:** Script for making predictions on individual images.
- **image_processing.py:** Contains image processing operations.
- **segmentation.py:** Contains image segmentation operations.
- **feature_extraction.py:** Contains feature extraction operations.
- **plant_disease_model.keras:** Saved trained model.
- **class_names.json:** Stores the class names used by the model.
- **requirements.txt:** Contains the required Python libraries.

---

## 11. Installation and Setup

Follow these steps to run the project on a local computer.

### Step 1: Install Python

Install a compatible Python version.

### Step 2: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate to the project directory:

```bash
cd Plant-Disease-Detection
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Environment

For Windows:

```bash
venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Add the Required Model Files

Make sure the following files are available inside the `models` folder:

- `plant_disease_model.keras`
- `class_names.json`

The trained model is required to run the prediction application.

### Step 7: Run the Application

```bash
streamlit run app.py
```

The application will open in your default web browser.

---

## 12. Limitations

Although the system can classify leaf images from the selected dataset, it has certain limitations.

- Prediction performance depends on the quality of uploaded images.
- Poor lighting, blurred photographs and complex backgrounds may affect predictions.
- The model is trained using a specific dataset and may not recognise every real-world plant disease.
- Confidence scores represent model outputs and should not be interpreted as guaranteed probabilities of correctness.
- Disease information and prevention suggestions are general recommendations.
- The system should not replace professional agricultural diagnosis.

---

## 13. Future Scope

The project can be improved in several ways:

1. Increase the diversity of training images.
2. Improve performance on real-world leaf photographs.
3. Include additional plant species and disease categories.
4. Develop more detailed disease-specific recommendations.
5. Add a database to store previous detection results.
6. Develop a mobile-friendly version of the application.
7. Deploy the application on a cloud platform.
8. Explore object detection and image segmentation for identifying affected regions of leaves.

---

## 14. Conclusion

The Plant Disease Detection System demonstrates the application of image processing and deep learning techniques in agriculture.

By combining a MobileNetV2-based classification model with an interactive Streamlit application, the project provides a practical way to analyse plant leaf images and identify possible disease categories.

The system supports multiple image uploads, displays prediction results with confidence scores, provides basic disease information and generates downloadable reports.

The project also provides a foundation for further development in agricultural image analysis and computer vision.

---

## 15. Acknowledgement

The project uses the publicly available PlantVillage dataset for training and validation.

The development also makes use of open-source Python libraries, including TensorFlow, Keras, OpenCV, NumPy, Pillow and Streamlit.

---

**Project:**  Smart Agriculture-Plant Disease Detection Using leaf Image processing 
**Domain:** Machine Learning / Deep Learning / Image Processing  
**Programming Language:** Python  
**Interface:** Streamlit