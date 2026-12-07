import os
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn import preprocessing
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
from keras.utils import to_categorical

filepath1= "C:/Users/Desktop/TON/Network_dataset_1.csv"
filepath2= "C:/Users/Desktop/TON/Network_dataset_2.csv"
filepath3= "C:/Users/Desktop/TON/Network_dataset_3.csv"
filepath4= "C:/Users/Desktop/TON/Network_dataset_4.csv"
filepath5= "C:/Users/Desktop/TON/Network_dataset_5.csv"
filepath6= "C:/Users/Desktop/TON/Network_dataset_6.csv"
filepath7= "C:/Users/Desktop/TON/Network_dataset_7.csv"
filepath8= "C:/Users/Desktop/TON/Network_dataset_8.csv"
filepath9= "C:/Users/Desktop/TON/Network_dataset_9.csv"
filepath10= "C:/Users/Desktop/TON/Network_dataset_10.csv"
filepath11= "C:/Users/Desktop/TON/Network_dataset_11.csv"
filepath12= "C:/Users/Desktop/TON/Network_dataset_12.csv"
filepath13= "C:/Users/Desktop/TON/Network_dataset_13.csv"
filepath14= "C:/Users/Desktop/TON/Network_dataset_14.csv"
filepath15= "C:/Users/Desktop/TON/Network_dataset_15.csv"
filepath16= "C:/Users/Desktop/TON/Network_dataset_16.csv"
filepath17= "C:/Users/Desktop/TON/Network_dataset_17.csv"
filepath18= "C:/Users/Desktop/TON/Network_dataset_18.csv"
filepath19= "C:/Users/Desktop/TON/Network_dataset_19.csv"
filepath20= "C:/Users/Desktop/TON/Network_dataset_20.csv"
filepath21= "C:/Users/Desktop/TON/Network_dataset_21.csv"
filepath22= "C:/Users/Desktop/TON/Network_dataset_22.csv"
filepath23= "C:/Users/Desktop/TON/Network_dataset_23.csv"

D1 = pd.read_csv(filepath1, low_memory=False)
D2 = pd.read_csv(filepath2, low_memory=False)
D3 = pd.read_csv(filepath3, low_memory=False)
D4 = pd.read_csv(filepath4, low_memory=False)
D5 = pd.read_csv(filepath5, low_memory=False)
D6 = pd.read_csv(filepath6, low_memory=False)
D7 = pd.read_csv(filepath7, low_memory=False)
D8 = pd.read_csv(filepath8, low_memory=False)
D9 = pd.read_csv(filepath9, low_memory=False)
D10 = pd.read_csv(filepath10, low_memory=False)
D11 = pd.read_csv(filepath11, low_memory=False)
D12 = pd.read_csv(filepath12, low_memory=False)
D13 = pd.read_csv(filepath13, low_memory=False)
D14 = pd.read_csv(filepath14, low_memory=False)
D15 = pd.read_csv(filepath15, low_memory=False)
D16 = pd.read_csv(filepath16, low_memory=False)
D17 = pd.read_csv(filepath17, low_memory=False)
D18 = pd.read_csv(filepath18, low_memory=False)
D19 = pd.read_csv(filepath19, low_memory=False)
D20 = pd.read_csv(filepath20, low_memory=False)
D21 = pd.read_csv(filepath21, low_memory=False)
D22 = pd.read_csv(filepath22, low_memory=False)
D23 = pd.read_csv(filepath23, low_memory=False)

mydata=pd.concat([D1, D2, D3, D4, D5, D6, D7, D8, D9, D10, D11, D12, D13, D14, D15, D16, 
                  D17, D18, D19, D20, D21, D22, D23],axis=0, sort=False, ignore_index=True)

mydata = mydata.sample(frac=0.15, random_state=42)
mydata.info()

mydata.drop('uid', axis=1, inplace=True)

from sklearn.preprocessing import LabelEncoder
labelencoder = LabelEncoder()
# Convert 'object' type columns to string
mydata['src_ip'] = mydata['src_ip'].astype(str)
mydata['dst_ip'] = mydata['dst_ip'].astype(str)
mydata['proto'] = mydata['proto'].astype(str)
mydata['service'] = mydata['service'].astype(str)
mydata['src_bytes'] = mydata['src_bytes'].astype(str)
mydata['conn_state'] = mydata['conn_state'].astype(str)
mydata['dns_query'] = mydata['dns_query'].astype(str)
mydata['dns_AA'] = mydata['dns_AA'].astype(str)
mydata['dns_RD'] = mydata['dns_RD'].astype(str)
mydata['dns_RA'] = mydata['dns_RA'].astype(str)
mydata['dns_rejected'] = mydata['dns_rejected'].astype(str)
mydata['ssl_version'] = mydata['ssl_version'].astype(str)
mydata['ssl_cipher'] = mydata['ssl_cipher'].astype(str)
mydata['ssl_resumed'] = mydata['ssl_resumed'].astype(str)
mydata['ssl_established'] = mydata['ssl_established'].astype(str)
mydata['ssl_subject'] = mydata['ssl_subject'].astype(str)
mydata['ssl_issuer'] = mydata['ssl_issuer'].astype(str)
mydata['http_trans_depth'] = mydata['http_trans_depth'].astype(str)
mydata['http_method'] = mydata['http_method'].astype(str)
mydata['http_uri'] = mydata['http_uri'].astype(str)
mydata['http_referrer'] = mydata['http_referrer'].astype(str)
mydata['http_version'] = mydata['http_version'].astype(str)
mydata['http_user_agent'] = mydata['http_user_agent'].astype(str)
mydata['http_orig_mime_types'] = mydata['http_orig_mime_types'].astype(str)
mydata['http_resp_mime_types'] = mydata['http_resp_mime_types'].astype(str)
mydata['weird_name'] = mydata['weird_name'].astype(str)
mydata['weird_addl'] = mydata['weird_addl'].astype(str)
mydata['weird_notice'] = mydata['weird_notice'].astype(str)

from sklearn.preprocessing import LabelEncoder
labelencoder = LabelEncoder()

# Encode 'object' columns
mydata['src_ip'] = labelencoder.fit_transform(mydata['src_ip'])
mydata['dst_ip'] = labelencoder.fit_transform(mydata['dst_ip'])
mydata['proto'] = labelencoder.fit_transform(mydata['proto'])
mydata['service'] = labelencoder.fit_transform(mydata['service'])
mydata['src_bytes'] = labelencoder.fit_transform(mydata['src_bytes'])
mydata['conn_state'] = labelencoder.fit_transform(mydata['conn_state'])
mydata['dns_query'] = labelencoder.fit_transform(mydata['dns_query'])
mydata['dns_AA'] = labelencoder.fit_transform(mydata['dns_AA'])
mydata['dns_RD'] = labelencoder.fit_transform(mydata['dns_RD'])
mydata['dns_RA'] = labelencoder.fit_transform(mydata['dns_RA'])
mydata['dns_rejected'] = labelencoder.fit_transform(mydata['dns_rejected'])
mydata['ssl_version'] = labelencoder.fit_transform(mydata['ssl_version'])
mydata['ssl_cipher'] = labelencoder.fit_transform(mydata['ssl_cipher'])
mydata['ssl_resumed'] = labelencoder.fit_transform(mydata['ssl_resumed'])
mydata['ssl_established'] = labelencoder.fit_transform(mydata['ssl_established'])
mydata['ssl_subject'] = labelencoder.fit_transform(mydata['ssl_subject'])
mydata['ssl_issuer'] = labelencoder.fit_transform(mydata['ssl_issuer'])
mydata['http_trans_depth'] = labelencoder.fit_transform(mydata['http_trans_depth'])
mydata['http_method'] = labelencoder.fit_transform(mydata['http_method'])
mydata['http_uri'] = labelencoder.fit_transform(mydata['http_uri'])
mydata['http_referrer'] = labelencoder.fit_transform(mydata['http_referrer'])
mydata['http_version'] = labelencoder.fit_transform(mydata['http_version'])
mydata['http_user_agent'] = labelencoder.fit_transform(mydata['http_user_agent'])
mydata['http_orig_mime_types'] = labelencoder.fit_transform(mydata['http_orig_mime_types'])
mydata['http_resp_mime_types'] = labelencoder.fit_transform(mydata['http_resp_mime_types'])
mydata['weird_name'] = labelencoder.fit_transform(mydata['weird_name'])
mydata['weird_addl'] = labelencoder.fit_transform(mydata['weird_addl'])
mydata['weird_notice'] = labelencoder.fit_transform(mydata['weird_notice'])

print("Class distribution:\n", mydata['label'].value_counts())

mydata.drop('label', axis=1, inplace=True)

mydata.replace([np.inf, -np.inf], np.nan, inplace=True)
mydata.dropna(inplace=True)
mydata.drop_duplicates(inplace=True)
mydata.reset_index(inplace=True, drop=True)

Label = {
    'scanning': 0, 'ddos': 1, 'dos': 2, 'xss': 3, 
    'password': 4, 'normal':5,  'backdoor':6, 'injection':7, 'ransomware':8, 'mitm':9
}
mydata['label'] = mydata['type'].map(Label)
mydata.drop('type', axis=1, inplace=True)

X = mydata.iloc[:, :-1].values
Y = mydata.iloc[:, -1].values

x_trainval, x_test, y_trainval, y_test = train_test_split(X, Y, test_size=0.3,  stratify=Y,  random_state=42 )
x_train, x_val, y_train, y_val = train_test_split( x_trainval, y_trainval, test_size=0.2,  stratify=y_trainval,  random_state=42 )

scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_val = scaler.transform(x_val)
x_test = scaler.transform(x_test)

from tensorflow.keras.utils import to_categorical

num_classes = len(np.unique(Y))

y_train_ohe = to_categorical(y_train, num_classes=num_classes)
y_val_ohe = to_categorical(y_val, num_classes=num_classes)
y_test_ohe = to_categorical(y_test, num_classes=num_classes)

print("Classes:", num_classes)
print("Training:", y_train_ohe.shape)
print("Validation:", y_val_ohe.shape)
print("Testing:", y_test_ohe.shape)


