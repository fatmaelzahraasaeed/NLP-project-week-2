import pickle
import re
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

model = load_model("model.h5")
tokenizer = pickle.load(open("tokenizer.pkl", "rb"))
le = pickle.load(open("label_encoder.pkl", "rb"))

max_len = 100
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text

def predict(text):

    text = text
    text = clean_text(text)

    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=max_len, padding='post')

    pred = model.predict(padded)

    label = le.inverse_transform([np.argmax(pred)])

    return label[0]

if __name__ == "__main__":
    while True:
        txt = input("Enter text: ")
        print("Prediction:", predict(txt))