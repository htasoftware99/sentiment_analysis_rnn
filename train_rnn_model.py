import numpy as np
import nltk
import matplotlib.pyplot as plt
from nltk.corpus import stopwords
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# Download NLTK stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Load and preprocess the IMDB dataset
max_features = 10000  # the most used words
maxlen = 500

(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=max_features)

# sample data
original_word_index = imdb.get_word_index()

# from word index to word
inv_word_index = { index + 3: word for word, index in original_word_index.items()}
inv_word_index[0] = "<PAD>" # 0: space padding
inv_word_index[1] = "<START>" # 1: beginning of a sentence
inv_word_index[2] = "<UNK>" # 2: unknown word

def decode_review(encoded_review):
    return ' '.join([inv_word_index.get(i, '?') for i in encoded_review])

movie_index = 0
print("first commnent review: (number of array):")
print(X_train[movie_index])

print("first commnent review: (words):")
print(decode_review(X_train[movie_index]))

print(f"Label: {'Positive' if y_train[movie_index] == 1 else 'Negative'}")

word_index = imdb.get_word_index()
index_to_word = {index + 3: word for word, index in word_index.items()} 
index_to_word[0] = "<PAD>"
index_to_word[1] = "<START>"
index_to_word[2] = "<UNK>"
word_to_index = {word: index for index, word in index_to_word.items()} 


def preprocess_review(encoded_review):
    words = [index_to_word.get(i, "") for i in encoded_review if i >= 3]

    cleaned = [
        word.lower() for word in words if word.isalpha() and word.lower() not in stop_words
    ]

    return [word_to_index.get(word, 2) for word in cleaned]

X_train = [preprocess_review(review) for review in X_train]
X_test = [preprocess_review(review) for review in X_test]

# Pad Sequences
X_train = pad_sequences(X_train, maxlen = maxlen)
X_test = pad_sequences(X_test, maxlen= maxlen)

# Build the RNN model
model = Sequential() 

model.add(Embedding(input_dim = max_features, output_dim = 32, input_length= maxlen))

model.add(SimpleRNN(units = 32)) 

model.add(Dense(1, activation = "sigmoid"))

model.compile(
    optimizer = "adam", 
    loss = "binary_crossentropy", 
    metrics = ["accuracy"]
)

print(model.summary())

# training
history = model.fit(
    X_train, y_train, 
    epochs = 2, 
    batch_size = 64, 
    validation_split = 0.2 
)

# Evaluate the model
def plot_history(hist):
    plt.figure(figsize = (12,4))

    # accuracy
    plt.subplot(1, 2, 1)
    plt.plot(hist.history["accuracy"], label = "Training")
    plt.plot(hist.history["val_accuracy"], label = "Validation")
    plt.title("Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()

    # loss plot
    plt.subplot(1, 2, 2)
    plt.plot(hist.history["loss"], label = "Training")
    plt.plot(hist.history["val_loss"], label = "Validation")
    plt.title("Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.show()

plot_history(history)

test_loss, test_acc = model.evaluate(X_test, y_test) # test
print(f"Test: {test_acc:.2f}")

model.save("rnn_duygu_model.keras")
print(f"model saved successfully")