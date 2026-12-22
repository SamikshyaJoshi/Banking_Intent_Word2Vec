# Banking Customer Query Intent Classification

A machine learning and deep learning web application that classifies banking customer queries into **77 distinct intent categories** using **Word2Vec** embeddings, a **Keras** neural network, and a **Streamlit** interface.

## Project Overview
Customers contact banking support with a wide range of requests—from delayed cards and PIN issues to pending transfers. This project automatically detects the intent behind a customer's query and displays the top 3 most likely categories along with confidence scores.

## Tech Stack
- **Language:** Python 3.12
- **NLP & Embeddings:** Gensim (`Word2Vec`), Regex preprocessing
- **Machine Learning / Deep Learning:** TensorFlow / Keras, Scikit-Learn (`StandardScaler`, `LabelEncoder`)
- **Data Processing:** Pandas, NumPy
- **Web App:** Streamlit

## Dataset Summary
- **`train.csv`:** 10,003 customer queries across 77 intent categories (`text`, `category`)
- **`test.csv`:** 3,080 customer queries (`text`, `category`)
- Zero missing values in both datasets

## Project Structure
```text
Banking_Intent_Word2Vec/
├── train.csv
├── test.csv
├── Banking_Intent_Classification.ipynb   # Exploratory & training notebook
├── train_model.py                        # Script to train and save artifacts
├── app.py                                # Streamlit web application
├── requirements.txt                      # Python dependencies
├── embedding_lookup.pkl                  # Saved Word2Vec word-vector dictionary
├── scaler.pkl                            # Saved StandardScaler
├── label_encoder.pkl                     # Saved LabelEncoder (77 classes)
└── intent_model.keras                    # Trained Keras classification model

## Live Demo
- **Streamlit App:** [Live Demo](YOUR_LIVE_APP_URL)

## Live Demo

https://YOUR_STREAMLIT_URL.streamlit.app
