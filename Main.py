from tkinter import messagebox
from tkinter import *
from tkinter import simpledialog
import tkinter
import matplotlib.pyplot as plt
import numpy as np
from tkinter import ttk
from tkinter import filedialog
import pandas as pd
from sklearn.model_selection import train_test_split

# ✅ USE TENSORFLOW.KERAS ONLY
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Activation, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

main = Tk()
main.title("IDENTIFING OF FAKE PROFILES ACROSS ONLINE SOCIAL NETWORKS BY USING NEURAL NETWORK")
main.geometry("1300x1200")
main.config(bg="lightgreen")

global filename
global X, Y
global X_train, X_test, y_train, y_test
global accuracy
global dataset
global model

def loadProfileDataset():    
    global filename
    global dataset
    outputarea.delete('1.0', END)
    filename = filedialog.askopenfilename(initialdir="Dataset")
    outputarea.insert(END, filename + " loaded\n\n")
    dataset = pd.read_csv(filename)
    outputarea.insert(END, str(dataset.head()))

def preprocessDataset():
    global X, Y
    global dataset
    global X_train, X_test, y_train, y_test
    outputarea.delete('1.0', END)

    cols = dataset.shape[1]   # total columns

    X = dataset.values[:, 0:cols-1]   # all except last
    Y = dataset.values[:, cols-1]     # last column is label

    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    X = X[indices]
    Y = Y[indices]

    Y = to_categorical(Y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42
    )

    outputarea.insert(END, "Dataset loaded successfully\n\n")
    outputarea.insert(END, "Total records : " + str(len(X)) + "\n")
    outputarea.insert(END, "Training records : " + str(len(X_train)) + "\n")
    outputarea.insert(END, "Testing records : " + str(len(X_test)) + "\n")

def executeANN():
    global model
    global accuracy
    outputarea.delete('1.0', END)

    model = Sequential()
    model.add(Dense(200, input_shape=(8,), activation='relu'))
    model.add(Dense(200, activation='relu'))
    model.add(Dense(2, activation='softmax'))

    optimizer = Adam(learning_rate=0.001)

    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    outputarea.insert(END, "ANN Model Training Started...\n\n")

    hist = model.fit(
        X_train, y_train,
        batch_size=5,
        epochs=200,
        verbose=2
    )

    results = model.evaluate(X_test, y_test, verbose=0)
    acc = results[1] * 100

    accuracy = hist.history
    outputarea.insert(END, "ANN model accuracy : " + str(acc) + "%\n")

def graph():
    acc = accuracy['accuracy']
    loss = accuracy['loss']

    plt.figure(figsize=(10,6))
    plt.grid(True)
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy / Loss')
    plt.plot(acc, color='green')
    plt.plot(loss, color='blue')
    plt.legend(['Accuracy', 'Loss'], loc='upper left')
    plt.title('ANN Accuracy & Loss Graph')
    plt.show()

def predictProfile():
    outputarea.delete('1.0', END)
    filename = filedialog.askopenfilename(initialdir="Dataset")
    test = pd.read_csv(filename)
    test = test.values[:, 0:8]

    # ✅ FIXED PREDICTION
    predictions = model.predict(test)
    predicted_classes = np.argmax(predictions, axis=1)

    for i in range(len(test)):
        if predicted_classes[i] == 0:
            msg = "Given Account Details Predicted As Genuine"
        else:
            msg = "Given Account Details Predicted As Fake"

        outputarea.insert(END, str(test[i]) + " " + msg + "\n\n")

def close():
    main.destroy()

font = ('times', 15, 'bold')
title = Label(main, text='IDENTIFING OF FAKE PROFILES ACROSS ONLINE SOCIAL NETWORKS BY USING NEURAL NETWORK')
title.config(font=font)
title.config(height=3, width=120)
title.place(x=0, y=5)

ff = ('times', 12, 'bold')

Button(main, text="Upload Social Network Profiles Dataset", command=loadProfileDataset, font=ff).place(x=20,y=100)
Button(main, text="Preprocess Dataset", command=preprocessDataset, font=ff).place(x=20,y=150)
Button(main, text="Run ANN Algorithm", command=executeANN, font=ff).place(x=20,y=200)
Button(main, text="ANN Accuracy & Loss Graph", command=graph, font=ff).place(x=20,y=250)
Button(main, text="Predict Fake/Genuine Profile using ANN", command=predictProfile, font=ff).place(x=20,y=300)
Button(main, text="Logout", command=close, font=ff).place(x=20,y=350)

outputarea = Text(main, height=30, width=85, font=('times', 12, 'bold'))
scroll = Scrollbar(outputarea)
outputarea.configure(yscrollcommand=scroll.set)
outputarea.place(x=400, y=100)

main.mainloop()
