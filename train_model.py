import re
import pickle
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.preprocessing import StandardScaler, LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

print("1. Loading datasets...")
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.split()

train_tokens = train_df["text"].apply(preprocess_text).tolist()
test_tokens = test_df["text"].apply(preprocess_text).tolist()

print("2. Training Word2Vec...")
w2v = Word2Vec(sentences=train_tokens, vector_size=100, window=5, min_count=2, workers=4)
embedding_lookup = {w: w2v.wv[w] for w in w2v.wv.index_to_key}
with open("embedding_lookup.pkl", "wb") as f:
    pickle.dump(embedding_lookup, f)

def vectorize(tokens_list, lookup, size=100):
    out = []
    for tokens in tokens_list:
        vecs = [lookup[w] for w in tokens if w in lookup]
        out.append(np.mean(vecs, axis=0) if vecs else np.zeros(size, dtype=np.float32))
    return np.array(out, dtype=np.float32)

X_train = vectorize(train_tokens, embedding_lookup, 100)
X_test = vectorize(test_tokens, embedding_lookup, 100)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

le = LabelEncoder()
y_train = le.fit_transform(train_df["category"])
y_test = le.transform(test_df["category"])
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

print("3. Training Keras model...")
model = Sequential([
    Dense(256, activation="relu", input_shape=(100,)),
    Dropout(0.3),
    Dense(128, activation="relu"),
    Dropout(0.3),
    Dense(len(le.classes_), activation="softmax")
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(X_train_scaled, y_train, validation_data=(X_test_scaled, y_test), epochs=25, batch_size=32, verbose=1)

model.save("intent_model.keras")
print("Done! All 4 files saved.")
