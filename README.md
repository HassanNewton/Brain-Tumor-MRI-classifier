# Brain Tumor MRI Classification using Deep Learning

This project builds a deep learning system to classify brain MRI scans into:

- Glioma
- Meningioma
- Pituitary tumor
- No tumor

## Tech stack
- TensorFlow / Keras
- ResNet50 (ImageNet transfer learning)
- t-SNE embedding visualization
- Streamlit app for inference

## Key steps

1. Custom CNN built from scratch → observed overfitting
2. Switched to ResNet50 transfer learning
3. Correct ImageNet preprocessing applied
4. Fine-tuned last ResNet layers for MRI features
5. Evaluated using confusion matrix & classification report
6. Visualized image embeddings with t-SNE

## Results

- Validation accuracy: ~86–90%
- Main confusion between meningioma and pituitary tumors
- t-SNE visualization confirms embedding overlap between these classes

## Run the app

pip install -r requirements-app.txt
streamlit run app.py

Upload an MRI image and get tumor prediction.


# To reproduce training notebook
pip install -r requirements-notebook.txt


## Why this project is interesting

This project demonstrates:
- Understanding of CNN architectures
- Proper transfer learning usage
- Model evaluation beyond accuracy
- Embedding visualization
- Deployment of a trained model as an app