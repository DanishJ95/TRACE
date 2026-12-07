import os
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn import preprocessing
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
from keras.utils import to_categorical

filepath= "C:/Users/Desktop/xiiotid.csv"
mydata = pd.read_csv(filepath, low_memory=False)
mydata.info()

mydata.drop('class1', axis='columns', inplace=True)
mydata.drop('class3', axis='columns', inplace=True)
mydata.drop('Scr_IP', axis='columns', inplace=True)
mydata.drop('Scr_port', axis='columns', inplace=True)
mydata.drop('Des_IP', axis='columns', inplace=True)
mydata.drop('Des_port', axis='columns', inplace=True)
mydata.drop('Scr_ip_bytes', axis='columns', inplace=True)
mydata.drop('Des_ip_bytes', axis='columns', inplace=True)

mydata.replace([np.inf, -np.inf], np.nan, inplace=True)
mydata.dropna(inplace=True)
mydata.drop_duplicates(inplace=True)
mydata.reset_index(inplace=True, drop=True)
mydata = mydata.sample(frac=1).reset_index(drop=True)

Results = set(mydata['class2'].values)
print(Results,end=" ")

attacks = {'Normal': 0 ,'Reconnaissance' :1, 'RDOS' :2, 'Weaponization': 3, 'Lateral _movement': 4, 'Exfiltration': 5, 'Tampering': 6, 
           'C&C' :7, 'Exploitation' :8, 'crypto-ransomware' :9 }
mydata['Label']=mydata['class2'].map(attacks)

mydata.drop('class2', axis='columns', inplace=True)

from sklearn.preprocessing import LabelEncoder
labelencoder = LabelEncoder()
# Convert 'object' type columns to string
mydata['Date'] = mydata['Date'].astype(str)
mydata['Timestamp'] = mydata['Timestamp'].astype(str)
mydata['Protocol'] = mydata['Protocol'].astype(str)
mydata['Service'] = mydata['Service'].astype(str)
mydata['Duration'] = mydata['Duration'].astype(str)
mydata['Scr_bytes'] = mydata['Scr_bytes'].astype(str)
mydata['Des_bytes'] = mydata['Des_bytes'].astype(str)
mydata['missed_bytes'] = mydata['missed_bytes'].astype(str)
mydata['Scr_pkts'] = mydata['Scr_pkts'].astype(str)
mydata['Des_pkts'] = mydata['Des_pkts'].astype(str)
mydata['anomaly_alert'] = mydata['anomaly_alert'].astype(str)
mydata['total_bytes'] = mydata['total_bytes'].astype(str)
mydata['total_packet'] = mydata['total_packet'].astype(str)
mydata['paket_rate'] = mydata['paket_rate'].astype(str)
mydata['byte_rate'] = mydata['byte_rate'].astype(str)
mydata['Scr_packts_ratio'] = mydata['Scr_packts_ratio'].astype(str)
mydata['Des_pkts_ratio'] = mydata['Des_pkts_ratio'].astype(str)
mydata['Scr_bytes_ratio'] = mydata['Scr_bytes_ratio'].astype(str)
mydata['Des_bytes_ratio'] = mydata['Des_bytes_ratio'].astype(str)
mydata['Avg_user_time'] = mydata['Avg_user_time'].astype(str)
mydata['Std_user_time'] = mydata['Std_user_time'].astype(str)
mydata['Avg_nice_time'] = mydata['Avg_nice_time'].astype(str)
mydata['Std_nice_time'] = mydata['Std_nice_time'].astype(str)
mydata['Avg_system_time'] = mydata['Avg_system_time'].astype(str)
mydata['Std_system_time'] = mydata['Std_system_time'].astype(str)
mydata['Avg_iowait_time'] = mydata['Avg_iowait_time'].astype(str)
mydata['Std_iowait_time'] = mydata['Std_iowait_time'].astype(str)
mydata['Avg_ideal_time'] = mydata['Avg_ideal_time'].astype(str)
mydata['Std_ideal_time'] = mydata['Std_ideal_time'].astype(str)
mydata['Avg_tps'] = mydata['Avg_tps'].astype(str)
mydata['Std_tps'] = mydata['Std_tps'].astype(str)
mydata['Avg_rtps'] = mydata['Avg_rtps'].astype(str)
mydata['Std_rtps'] = mydata['Std_rtps'].astype(str)
mydata['Avg_wtps'] = mydata['Avg_wtps'].astype(str)
mydata['Std_wtps'] = mydata['Std_wtps'].astype(str)
mydata['Avg_ldavg_1'] = mydata['Avg_ldavg_1'].astype(str)
mydata['Std_ldavg_1'] = mydata['Std_ldavg_1'].astype(str)
mydata['Avg_kbmemused'] = mydata['Avg_kbmemused'].astype(str)
mydata['Std_kbmemused'] = mydata['Std_kbmemused'].astype(str)
mydata['Avg_num_Proc/s'] = mydata['Avg_num_Proc/s'].astype(str)
mydata['Std_num_proc/s'] = mydata['Std_num_proc/s'].astype(str)
mydata['Avg_num_cswch/s'] = mydata['Avg_num_cswch/s'].astype(str)
mydata['std_num_cswch/s'] = mydata['std_num_cswch/s'].astype(str)
mydata['is_syn_only'] = mydata['is_syn_only'].astype(str)
mydata['Is_SYN_ACK'] = mydata['Is_SYN_ACK'].astype(str)
mydata['is_pure_ack'] = mydata['is_pure_ack'].astype(str)
mydata['is_with_payload'] = mydata['is_with_payload'].astype(str)
mydata['FIN or RST'] = mydata['FIN or RST'].astype(str)
mydata['Bad_checksum'] = mydata['Bad_checksum'].astype(str)
mydata['is_SYN_with_RST'] = mydata['is_SYN_with_RST'].astype(str)

from sklearn.preprocessing import LabelEncoder
labelencoder = LabelEncoder()
# Encode 'object' columns
mydata['Date'] = labelencoder.fit_transform(mydata['Date'])
mydata['Timestamp'] = labelencoder.fit_transform(mydata['Timestamp'])
mydata['Protocol'] = labelencoder.fit_transform(mydata['Protocol'])
mydata['Service'] = labelencoder.fit_transform(mydata['Service'])
mydata['Duration'] = labelencoder.fit_transform(mydata['Duration'])
mydata['Scr_bytes'] = labelencoder.fit_transform(mydata['Scr_bytes'])
mydata['Des_bytes'] = labelencoder.fit_transform(mydata['Des_bytes'])
mydata['missed_bytes'] = labelencoder.fit_transform(mydata['missed_bytes'])
mydata['Scr_pkts'] = labelencoder.fit_transform(mydata['Scr_pkts'])
mydata['Des_pkts'] = labelencoder.fit_transform(mydata['Des_pkts'])
mydata['anomaly_alert'] = labelencoder.fit_transform(mydata['anomaly_alert'])
mydata['total_bytes'] = labelencoder.fit_transform(mydata['total_bytes'])
mydata['total_packet'] = labelencoder.fit_transform(mydata['total_packet'])
mydata['paket_rate'] = labelencoder.fit_transform(mydata['paket_rate'])
mydata['byte_rate'] = labelencoder.fit_transform(mydata['byte_rate'])
mydata['Scr_packts_ratio'] = labelencoder.fit_transform(mydata['Scr_packts_ratio'])
mydata['Des_pkts_ratio'] = labelencoder.fit_transform(mydata['Des_pkts_ratio'])
mydata['Scr_bytes_ratio'] = labelencoder.fit_transform(mydata['Scr_bytes_ratio'])
mydata['Des_bytes_ratio'] = labelencoder.fit_transform(mydata['Des_bytes_ratio'])
mydata['Avg_user_time'] = labelencoder.fit_transform(mydata['Avg_user_time'])
mydata['Std_user_time'] = labelencoder.fit_transform(mydata['Std_user_time'])
mydata['Avg_nice_time'] = labelencoder.fit_transform(mydata['Avg_nice_time'])
mydata['Std_nice_time'] = labelencoder.fit_transform(mydata['Std_nice_time'])
mydata['Avg_system_time'] = labelencoder.fit_transform(mydata['Avg_system_time'])
mydata['Std_system_time'] = labelencoder.fit_transform(mydata['Std_system_time'])
mydata['Avg_iowait_time'] = labelencoder.fit_transform(mydata['Avg_iowait_time'])
mydata['Std_iowait_time'] = labelencoder.fit_transform(mydata['Std_iowait_time'])
mydata['Avg_ideal_time'] = labelencoder.fit_transform(mydata['Avg_ideal_time'])
mydata['Std_ideal_time'] = labelencoder.fit_transform(mydata['Std_ideal_time'])
mydata['Avg_tps'] = labelencoder.fit_transform(mydata['Avg_tps'])
mydata['Std_tps'] = labelencoder.fit_transform(mydata['Std_tps'])
mydata['Avg_rtps'] = labelencoder.fit_transform(mydata['Avg_rtps'])
mydata['Std_rtps'] = labelencoder.fit_transform(mydata['Std_rtps'])
mydata['Avg_wtps'] = labelencoder.fit_transform(mydata['Avg_wtps'])
mydata['Std_wtps'] = labelencoder.fit_transform(mydata['Std_wtps'])
mydata['Avg_ldavg_1'] = labelencoder.fit_transform(mydata['Avg_ldavg_1'])
mydata['Std_ldavg_1'] = labelencoder.fit_transform(mydata['Std_ldavg_1'])
mydata['Avg_kbmemused'] = labelencoder.fit_transform(mydata['Avg_kbmemused'])
mydata['Std_kbmemused'] = labelencoder.fit_transform(mydata['Std_kbmemused'])
mydata['Avg_num_Proc/s'] = labelencoder.fit_transform(mydata['Avg_num_Proc/s'])
mydata['Std_num_proc/s'] = labelencoder.fit_transform(mydata['Std_num_proc/s'])
mydata['Avg_num_cswch/s'] = labelencoder.fit_transform(mydata['Avg_num_cswch/s'])
mydata['std_num_cswch/s'] = labelencoder.fit_transform(mydata['std_num_cswch/s'])
# Encode 'bool' columns
mydata['is_syn_only'] = labelencoder.fit_transform(mydata['is_syn_only'])
mydata['Is_SYN_ACK'] = labelencoder.fit_transform(mydata['Is_SYN_ACK'])
mydata['is_pure_ack'] = labelencoder.fit_transform(mydata['is_pure_ack'])
mydata['is_with_payload'] = labelencoder.fit_transform(mydata['is_with_payload'])
mydata['FIN or RST'] = labelencoder.fit_transform(mydata['FIN or RST'])
mydata['Bad_checksum'] = labelencoder.fit_transform(mydata['Bad_checksum'])
mydata['is_SYN_with_RST'] = labelencoder.fit_transform(mydata['is_SYN_with_RST'])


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

