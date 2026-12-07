# ------------------------------------------------------------
# Train the model
# ------------------------------------------------------------
history = model.fit(
    x_train, y_train_ohe,
    validation_data=(x_val, y_val_ohe),
    epochs=20,  
    batch_size=128,  
    verbose=1,
    callbacks=[lr_scheduler, early_stopping]
)

predict_prob=model.predict([x_test])
predict_classes=np.argmax(predict_prob,axis=1)
prediction = model.predict(x_test)
prediction =prediction.argmax(1)

from sklearn.preprocessing import label_binarize

#Overall ROC
y_test_binarized = label_binarize(y_test, classes=np.arange(num_classes))

# Class names (modify these names as per your actual class names)
class_names = ['Benign', 'Mirai_udp', 'Mirai_syn', 'Mirai_ack', 
    'Mirai_scan', 'Gafgyt_combo', 'Gafgyt_junk', 'Gafgyt_scan']

# Compute ROC curve and ROC area for each class
fpr = dict()
tpr = dict()
roc_auc = dict()
for i in range(num_classes):
    fpr[i], tpr[i], _ = roc_curve(y_test_binarized[:, i], predict_prob[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# Compute micro-average ROC curve and ROC area
fpr["micro"], tpr["micro"], _ = roc_curve(y_test_binarized.ravel(), predict_prob.ravel())
roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

# Compute macro-average ROC curve and ROC area
# First aggregate all false positive rates
all_fpr = np.unique(np.concatenate([fpr[i] for i in range(num_classes)]))

# Then interpolate all ROC curves at this points
mean_tpr = np.zeros_like(all_fpr)
for i in range(num_classes):
    mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])

# Finally average it and compute AUC
mean_tpr /= num_classes
fpr["macro"] = all_fpr
tpr["macro"] = mean_tpr
roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

# Plot ROC curves for each class, micro-average, and macro-average
plt.figure(figsize=(7, 5))  # Increase figure size for better visibility

# Plot ROC curve for each class
for i in range(num_classes):
    plt.plot(fpr[i], tpr[i], label=f'ROC Curve of {class_names[i]} (area = {roc_auc[i]:.4f})')

# Plot micro-average ROC curve
plt.plot(fpr["micro"], tpr["micro"],
         label=f'micro-average ROC curve (area = {roc_auc["micro"]:.4f})',
         color='deeppink', linestyle=':', linewidth=4)

# Plot macro-average ROC curve
plt.plot(fpr["macro"], tpr["macro"],
         label=f'macro-average ROC curve (area = {roc_auc["macro"]:.4f})',
         color='navy', linestyle=':', linewidth=4)

# Plot the diagonal line
#plt.plot([0, 1], [0, 1], 'k--')

# Set the limits from 0.9 to 1.0
plt.xlim([0.0, 0.1])
plt.ylim([0.95, 1.001])

plt.xlabel('False Positive Rate', fontsize=16)
plt.ylabel('True Positive Rate', fontsize=16)
#plt.title('Receiver Operating Characteristic (Zoomed In)')

# Place the legend inside the plot area
plt.legend(loc='lower right', fontsize=12.5, title_fontsize='xx-large')

plt.grid()
plt.tight_layout()  # Adjust subplots to give space for the legend
plt.savefig('baiotROC.png', format='png', dpi=300, bbox_inches='tight')
plt.show()


print("Accuracy:" + str(accuracy_score(y_test, prediction)* 100))
#print("Precision:" + str (precision_score(y_test, prediction)*100))
#precsion   
print(precision_score(y_test, prediction, average="macro"))
#Reacall    
print(recall_score(y_test, prediction, average="macro"))
#f1 score
print(f1_score(y_test, prediction, average="macro"))

from sklearn.metrics import classification_report, confusion_matrix

# Convert y_test to class labels if it's one-hot encoded
if len(y_test.shape) > 1 and y_test.shape[1] > 1:
    y_test_labels = np.argmax(y_test, axis=1)
else:
    y_test_labels = y_test

print(classification_report(y_test_labels, predict_classes))
cm = confusion_matrix(y_test_labels, predict_classes)
print("Confusion Matrix:\n", cm)

import scikitplot as skplt
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns

# Define class names
class_names = ['Benign', 'Mirai_udp', 'Mirai_syn', 'Mirai_ack', 
    'Mirai_scan', 'Gafgyt_combo', 'Gafgyt_junk', 'Gafgyt_scan']

# Assuming y_test and prediction are defined elsewhere
# Calculate the confusion matrix
cm = confusion_matrix(y_test, prediction)
# Create a custom colormap
cmap = sns.color_palette("YlGn", as_cmap=True)  # Yellow-to-Green gradient

# Plot the confusion matrix using seaborn
plt.figure(figsize=(10, 8))
ax = sns.heatmap(cm, annot=True, fmt='d', cmap=cmap, xticklabels=class_names, yticklabels=class_names, cbar=False)
plt.xticks(rotation=45, ha='right', fontsize=12)
plt.yticks(rotation=0, fontsize=12)
plt.xlabel('Predicted labels', fontsize=16)
plt.ylabel('True labels', fontsize=16)
#plt.title('Confusion Matrix')
plt.tight_layout()  # Adjust layout to make room for rotated x labels
plt.savefig('baiotcm.png', format='png', dpi=300, bbox_inches='tight')
plt.rcParams['figure.dpi'] = 300
plt.show()


import scikitplot as skplt
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

# Class names
class_names = ['Benign', 'Mirai_udp', 'Mirai_syn', 'Mirai_ack', 
    'Mirai_scan', 'Gafgyt_combo', 'Gafgyt_junk', 'Gafgyt_scan']
# Assuming y_test and prediction are defined elsewhere
# Calculate the confusion matrix
cm = confusion_matrix(y_test, prediction)

# Normalize the confusion matrix
cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

# Create a custom colormap
cmap = sns.color_palette("YlGn", as_cmap=True)  # Yellow-to-Green gradient

# Plot the normalized confusion matrix using seaborn
plt.figure(figsize=(10, 8))
sns.heatmap(cm_normalized, annot=True, fmt='.3f', cmap=cmap, xticklabels=class_names, yticklabels=class_names, cbar=False)
plt.xticks(rotation=45, ha='right', fontsize=12)
plt.yticks(rotation=0, fontsize=12)
plt.xlabel('Predicted labels', fontsize=16)
plt.ylabel('True labels', fontsize=16)
#plt.title('Normalized Confusion Matrix')
plt.tight_layout()  # Adjust layout to make room for rotated x labels
# Print the normalized confusion matrix for reference
print("Normalized Confusion Matrix:\n", cm_normalized)
# Set the resolution of the figure for better output quality
plt.rcParams['figure.dpi'] = 300
plt.savefig('baiotcmnormalized.png', format='png', dpi=300, bbox_inches='tight')
plt.show()

FP = cm.sum(axis=0) - np.diag(cm)  
FN = cm.sum(axis=1) - np.diag(cm)
TP = np.diag(cm)
TN = cm.sum() - (FP + FN + TP)
FP = FP.astype(float)
FN = FN.astype(float)
TP = TP.astype(float)
TN = TN.astype(float)
TPR = TP/(TP+FN)
TNR = TN/(TN+FP) 
FPR = FP/(FP+TN)
FNR = FN/(TP+FN)
FDR = FP/(TP+FP)
FOR = FN/(FN+TN)
PPV = TP/(TP+FP)
NPV = TN/(TN+FN)
# Overall accuracy
ACC = (TP+TN)/(TP+FP+FN+TN)
Precision  = TP / (FP + TP)
Recall = TP / (FN + TP)
F1 = 2* Precision * Recall/ (Precision + Recall )
MCC = matthews_corrcoef(y_test_labels, predict_classes)


