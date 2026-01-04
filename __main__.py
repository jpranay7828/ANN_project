import tensorflow as tf 
#importing basic libarary
import numpy as np 
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential 
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import LeakyReLU, PReLU, ReLU
from tensorflow.keras.layers import Dropout
from sklearn.metrics import confusion_matrix, accuracy_score
#Reading data 
print("Reading data")
df = pd.read_csv("Churn_Modelling.csv")

#Diving data into dependent and independent features
print("Breaking data into dependent and independent")
X = df.iloc[:,3:13]
Y = df.iloc[:,13]

#changing columns using one hot encoding
print("Converting string column into numerical using one hot encoding")
geography = pd.get_dummies(X['Geography'],drop_first= True)
gender = pd.get_dummies(X['Gender'],drop_first= True)

#will drop encoded columns
print("Dropping columns")
X = X.drop(['Geography','Gender'],axis= 1)

#concatenate
print("Concatenate encoded columns")
X = pd.concat([X,geography,gender], axis=1)

#Train test split
print("Splitting data into train and test")
X_train,X_test, Y_train, Y_test = train_test_split(X, Y, test_size= 0.2, random_state=0)

#Feature scaling
print("Standard Scaler is applied")
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

#Intiliaze ANN
print("Intiliaze ANN")
classifier = Sequential()

#Adding input layer
print("Adding input layer nodes will be 11 because we have 11 features in dataset")
classifier.add(Dense(units = 11 ,activation = 'relu'))

#Adding first hidden layer
print("Adding hidden layer 1 nodes will random anything")
classifier.add(Dense(units = 7 ,activation = 'relu'))
classifier.add(Dropout(0.2))

#Adding second hidden layer
print("Adding hidden layer 2 nodes will random anything")
classifier.add(Dense(units = 6 ,activation = 'relu'))
classifier.add(Dropout(0.3))

#Adding output layer
print("Adding output layer")
classifier.add(Dense(1 ,activation = 'sigmoid'))

#Learning rate for Adam optimizer
opt = tf.keras.optimizers.Adam(learning_rate= 0.01)

#Compiling entire model
print("Compiling entire model")
classifier.compile(optimizer = opt,
                   loss = 'binary_crossentropy',
                   metrics = ['accuracy'])

#Early stopping
'''
This will help us to understand how many Epocs should we take for a modelto train on our data
'''
print('Early stopping calcuation for the exact number of Epocs')
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor= 'val_loss',
    min_delta= 0.0001,
    patience= 20,
    verbose= 1,
    mode= 'auto',
    baseline= None,
    restore_best_weights= False
)

#Training the model
print("Model training")
model_history = classifier.fit(X_train, 
                               Y_train, 
                               validation_split = 0.33,
                               batch_size = 10,
                               epochs = 1000,
                               callbacks = early_stopping)

#Predicting and evaluating model
print("Model prediction")
y_pred = classifier.predict(X_test)
y_pred = (y_pred >= 0.5)


#Making confusion matrix and accuracy
cm = confusion_matrix(Y_test, y_pred)
print(cm)

print("Calculating accuracy socre")
score = accuracy_score(y_pred, Y_test)
print(f"Model prediction score is {score}")
