# Student Performance Prediction System

## Overview
A machine learning capstone project for SkillOrbit that predicts student performance and highlights study-habit patterns using exploratory data analysis (EDA) charts and trained classification models.

## Models Compared (Google Colab)
- **Logistic Regression:** 96.67% accuracy (selected as best model, saved to `model.pkl`)
- **Random Forest:** 90.00% accuracy
- **Decision Tree:** 80.00% accuracy

## Project Files
- `Untitled0.ipynb` — Google Colab notebook containing model training and evaluation
- `train_model.py` — Training and evaluation script
- `app.py` — Streamlit application code for the prediction interface
- `requirements.txt` — Python dependencies
- `student_data.csv` — Dataset used for training and analysis
- `model.pkl` — Saved Logistic Regression model
- `eda_distribution.png` — Feature distribution chart
- `eda_heatmap.png` — Feature correlation heatmap

## Execution Note
Model training and artifact generation were completed in Google Colab due to local Windows Application Control DLL restrictions on the workstation.
