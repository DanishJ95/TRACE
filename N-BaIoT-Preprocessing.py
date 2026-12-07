import os
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn import preprocessing
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
from keras.utils import to_categorical

filepath= "C:/Users/Desktop/Baiot.csv"
mydata = pd.read_csv(filepath, low_memory=False)
mydata.info()

Label = {
    'Benign': 0, 'Mirai_udp': 1, 'Mirai_syn': 2, 'Mirai_ack': 3, 
    'Mirai_scan': 4, 'Gafgyt_combo': 5, 'Gafgyt_junk': 6, 'Gafgyt_scan': 7
}
mydata['label'] = mydata['type'].map(Label)
mydata.drop('type', axis=1, inplace=True)

mydata.replace([np.inf, -np.inf], np.nan, inplace=True)
mydata.dropna(inplace=True)
mydata.drop_duplicates(inplace=True)
mydata.reset_index(inplace=True, drop=True)

X = mydata.iloc[:, :-1].values
Y = mydata.iloc[:, -1].values


x_trainval, x_test, y_trainval, y_test = train_test_split(X, Y, test_size=0.3,  stratify=Y,  random_state=42 )
x_train, x_val, y_train, y_val = train_test_split( x_trainval, y_trainval, test_size=0.2,  stratify=y_trainval,  random_state=42 )

scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_val = scaler.transform(x_val)
x_test = scaler.transform(x_test)


num_classes = len(np.unique(Y))
y_train_ohe = to_categorical(y_train, num_classes=num_classes)
y_val_ohe = to_categorical(y_val, num_classes=num_classes)
y_test_ohe = to_categorical(y_test, num_classes=num_classes)
print("Classes:", num_classes)
print("Training:", y_train_ohe.shape)
print("Validation:", y_val_ohe.shape)
print("Testing:", y_test_ohe.shape)