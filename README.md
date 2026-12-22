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
```

## How to Run Locally

1. **Clone the repository**
   ```bash
   git clone [https://github.com/SamikshyaJoshi/Banking_Intent_Word2Vec.git](https://github.com/SamikshyaJoshi/Banking_Intent_Word2Vec.git)
   cd Banking_Intent_Word2Vec
   ```

2. **Create and activate a virtual environment**
   ```powershell
   python -m venv myenv
   .\myenv\Scripts\activate
   ```

3. **Install dependencies**
   ```powershell
   pip install -r requirements.txt
   ```

4. **(Optional) Retrain the model and regenerate artifacts**
   ```powershell
   python train_model.py
   ```

5. **Launch the Streamlit app**
   ```powershell
   streamlit run app.py
   ```

## Example Usage
- **Input Query:** `"I still have not received my new card, I ordered it over a week ago."`
- **Predicted Intent:** `card_arrival` (with confidence score and top 3 predictions)

## Live Demo

https://bankingintentword2vec-pr4bvzb4xw5dccoscytrjy.streamlit.app/

## Author
- **Samiksha Joshi** — [GitHub](https://github.com/SamikshyaJoshi)
