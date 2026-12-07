import lime
import lime.lime_tabular
import numpy as np

# Assuming `mydata` is your DataFrame
X = mydata.iloc[:, :-1]  # This will keep the DataFrame with column names
feature_names = list(X.columns)  # Get the column names from the DataFrame
class_names = ['Benign', 'Mirai_udp', 'Mirai_syn', 'Mirai_ack', 
    'Mirai_scan', 'Gafgyt_combo', 'Gafgyt_junk', 'Gafgyt_scan']


# Define the LIME explainer
explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data=x_train,
    feature_names=feature_names,
    class_names=class_names,
    mode='classification'
)

# Select one instance to explain
i = 10349  # You can change this to any index in the test set

# Function to predict using the Keras model (without reshaping)
def predict_fn(x):
    return model.predict(x)

# Generate explanation
exp = explainer.explain_instance(
    data_row=x_test[i],
    predict_fn=predict_fn,
    num_features=9,
    labels=[1]  # Explain attack type
)

# Visualize explanation in notebook or save as HTML
exp.show_in_notebook(show_table=True, show_all=False)

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Assuming X is a DataFrame containing original feature names
feature_names = list(X.columns)

instances_to_plot = 10
all_weights = []

for idx in range(instances_to_plot):
    # Reshape input correctly if using sequence data (e.g., Transformer models)
    instance = x_test[idx]
    
    # If the instance has shape [timesteps, features], flatten it
    if len(instance.shape) == 2:
        instance_flat = instance.flatten()
    else:
        instance_flat = instance  # Already flat
    
    # Generate LIME explanation
    exp_i = explainer.explain_instance(instance_flat, predict_fn, num_features=10)
    label = exp_i.available_labels()[0]
    weights = dict(exp_i.as_map()[label])

    # Align weights with feature indices
    sorted_weights = [weights.get(i, 0) for i in range(len(feature_names))]
    all_weights.append(sorted_weights)

# Convert to NumPy array
all_weights = np.array(all_weights)

# Step 1: Compute mean absolute importance per feature
mean_abs_importance = np.mean(np.abs(all_weights), axis=0)

# Step 2: Get indices of top 10 most important features
top_k = 10
top_feature_indices = np.argsort(mean_abs_importance)[-top_k:][::-1]  # Descending order

# Step 3: Subset weights and feature names for top features
top_weights = all_weights[:, top_feature_indices]
top_feature_names = [feature_names[i] for i in top_feature_indices]

import matplotlib.pyplot as plt
import seaborn as sns

# Plot as heatmap
plt.figure(figsize=(6, 6))

# Remove colorbar and increase label sizes
sns.heatmap(top_weights, cmap='coolwarm', xticklabels=top_feature_names, annot=True, fmt=".3f", cbar=False)

# Increase font size of x and y axis labels
plt.ylabel("Sample Index", fontsize=14)
plt.xlabel("Features", fontsize=14)

# Optional: Increase the font size of tick labels
plt.xticks(rotation=90, fontsize=10)
plt.yticks(fontsize=10)

# Optionally save the figure
plt.savefig('baiot heatmap lime.png', format='png', dpi=300, bbox_inches='tight')

plt.tight_layout()
plt.show()


import numpy as np
import matplotlib.pyplot as plt
from math import pi
import random
import tensorflow as tf

# Set seeds for reproducibility
np.random.seed(42)
random.seed(42)
tf.random.set_seed(42)

# Define the instance to visualize
instance_idx = 150 # Change this to visualize another sample
top_n = 10  # Number of top features to plot

# Prepare the instance correctly based on input shape
instance = x_test[instance_idx]

if len(instance.shape) == 2:
    instance_flat = instance.flatten()  # Flatten if time series or sequence data
else:
    instance_flat = instance  # Already flat

# Generate LIME explanation
exp = explainer.explain_instance(instance_flat, predict_fn, num_features=top_n)
label = exp.available_labels()[0]
weights = dict(exp.as_map()[label])

# Extract top features and their weights
top_features = sorted(weights.items(), key=lambda x: abs(x[1]), reverse=True)[:top_n]

# Get actual feature names and values
features = [feature_names[f] for f, _ in top_features]
values = [v for _, v in top_features]

# Radar chart setup
angles = [n / float(top_n) * 2 * pi for n in range(top_n)]
values += values[:1]  # Close the loop in the radar chart
angles += angles[:1]

# Plotting
plt.figure(figsize=(8, 8))
ax = plt.subplot(111, polar=True)

# Line and fill
ax.plot(angles, values, linewidth=1, linestyle='--', marker='o', color='crimson')
ax.fill(angles, values, color='crimson', alpha=0.5)

# Set feature names as angular ticks
ax.set_xticks(angles[:-1])
ax.set_xticklabels(features, fontsize=10)

# Adjust label positions outward for clarity
for label_obj, angle in zip(ax.get_xticklabels(), angles[:-1]):
    label_obj.set_horizontalalignment('center')
    label_obj.set_verticalalignment('center')
    # Slightly offset the labels outward
    x, y = label_obj.get_position()
    label_obj.set_position((x * 1.15, y * 1.15))

# Add value annotations near the dots
for i in range(top_n):
    angle = angles[i]
    value = values[i]
    ax.text(angle, value + 0.001 * 1.6, f"{value:.3f}",
            fontsize=9, ha='center', va='center', color='black')

# Title
#plt.title(f"Top {top_n} LIME Feature Contributions for Instance {instance_idx}", pad=20)
plt.tight_layout()

# Optionally save the radar chart
plt.savefig('nbatio radar 150th sample.png', format='png', dpi=300, bbox_inches='tight')

plt.show()

