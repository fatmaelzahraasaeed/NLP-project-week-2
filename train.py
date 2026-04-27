import pandas as pd
import numpy as np
import pickle
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
import string 
import re
import seaborn as sns
import matplotlib.pyplot as plt
from nltk import word_tokenize,sent_tokenize,WordNetLemmatizer,pos_tag
from nltk.corpus import stopwords, wordnet
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Bidirectional, Dense, Dropout, SpatialDropout1D
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import classification_report, confusion_matrix

#Reading the data 
df=pd.read_excel(r'C:\Users\Fatma\Downloads\nlp course\week 2\NLP_Neurova_toxic_content_classification.xlsx')
#Data Cleaning and preprocessing 
def clean_text(text):
    text=text.lower()
    text=re.sub(r'[^\w\s]','',text)
    text=re.sub(r'[\d]','',text)

    stop_words = set(stopwords.words('english'))
    tokens=word_tokenize(text)
    tokens=[i for i in tokens if i not in stop_words]
    

    lemmatizer=WordNetLemmatizer()
    tokens=[lemmatizer.lemmatize(i) for i in tokens]
    
    return ' '.join(tokens)

df['query'] = df['query'].apply(clean_text)
df['image descriptions'] = df['image descriptions'].apply(clean_text)

#Data Augmentation 
def synonym_replacement(sentence):
    words = sentence.split()
    new_words = words.copy()

    for i, word in enumerate(words):
        synonyms = wordnet.synsets(word)
        if synonyms:
            synonym = synonyms[0].lemmas()[0].name()
            if synonym.lower() != word.lower():
                new_words[i] = synonym

    return " ".join(new_words)

augmented_texts = df['query'].apply(lambda x: synonym_replacement(str(x)))

df_aug = df.copy()
df_aug['query'] = augmented_texts

#Merging the two datasets together
df = pd.concat([df, df_aug]).sample(frac=1, random_state=42)

#Splitting data into x,y
X = df['query'].astype(str)
y = df['Toxic Category'].astype(str)

#Splitting data into x_train, x_test, y_train, y_test
X_train, X_test, y_train, y_test = train_test_split(X, y,test_size=0.2,random_state=42,stratify=y)

#convert the target column into numerical form 
le = LabelEncoder()
y_train = le.fit_transform(y_train)
y_test = le.transform(y_test)
num_classes = len(le.classes_)

#Class weights 
classes = np.unique(y_train)
weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
class_weight = dict(zip(classes, weights))

#Tokenize the features 
tokenizer = Tokenizer(num_words=20000, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train)

X_train = tokenizer.texts_to_sequences(X_train)
X_test = tokenizer.texts_to_sequences(X_test)

#Padding
max_len = 100
X_train = pad_sequences(X_train, maxlen=max_len, padding='post')
X_test = pad_sequences(X_test, maxlen=max_len, padding='post')

#Model Training 
model = Sequential([
    Embedding(input_dim=20000, output_dim=128),

    SpatialDropout1D(0.3),

    Bidirectional(LSTM(64, return_sequences=True, dropout=0.3, recurrent_dropout=0.3)),
    Bidirectional(LSTM(32, dropout=0.3, recurrent_dropout=0.3)),

    Dense(64, activation='relu'),
    Dropout(0.5),

    Dense(num_classes, activation='softmax')])

model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])

early_stop = EarlyStopping(monitor='val_loss',patience=2,restore_best_weights=True)

history = model.fit( X_train, y_train,validation_data=(X_test, y_test),epochs=10,batch_size=32,class_weight=class_weight,callbacks=[early_stop])

#Model evaluation using accuracy, precsion, recall, f1-score
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)
print(classification_report(y_test,y_pred,target_names=le.classes_))

# save the model 
model.save("model.h5")
with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)