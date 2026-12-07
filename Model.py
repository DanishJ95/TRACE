import os
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn import preprocessing
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
from keras.utils import to_categorical
from keras.models import Sequential, Model
from keras.layers import (LSTM, GRU, Dense, Dropout, Input, RepeatVector,Bidirectional)
from sklearn.metrics import (precision_score, recall_score, f1_score, accuracy_score, confusion_matrix, classification_report, matthews_corrcoef, roc_curve, auc)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import label_binarize
from sklearn.datasets import load_digits
from itertools import cycle
import matplotlib.pyplot as plt
import scikitplot as skplt
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.layers import Conv1D
from tensorflow.keras.layers import Multiply
from tensorflow.keras.layers import (Input, Dense, Dropout, GlobalAveragePooling1D,Multiply, LayerNormalization, MultiHeadAttention, Conv1D, RepeatVector)
import tensorflow as tf
import numpy as np
from tensorflow.keras.layers import Input, Dense, Conv1D, GlobalAveragePooling1D, Multiply, Dropout, LayerNormalization, BatchNormalization, Add, MultiHeadAttention
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.layers import ReLU



SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
SEQ_TOKENS = 16
TOKEN_DIM = 32
CODEBOOK_SIZE = 256
MIXER_CHANNELS = 128
CRA_HEADS = 4
CRA_KEYDIM = 32
DROPOUT = 0.2
EPOCHS = 10
BATCH_SIZE = 128
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4


# ------------------------------------------------------------
# Neural Flow Tokenizer (Vector Quantizer style)
# ------------------------------------------------------------
class VectorQuantizer(tf.keras.layers.Layer):
    def __init__(self, num_embeddings, embedding_dim, beta=0.25, **kwargs):
        super(VectorQuantizer, self).__init__(**kwargs)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.beta = beta

    def build(self, input_shape):
        self.embeddings = self.add_weight(
            shape=(self.num_embeddings, self.embedding_dim),
            initializer="glorot_uniform",
            trainable=True,
            name="embeddings"
        )

    def call(self, inputs):
        input_shape = tf.shape(inputs)
        flat_inputs = tf.reshape(inputs, [-1, self.embedding_dim])
        distances = (
            tf.reduce_sum(flat_inputs**2, axis=1, keepdims=True)
            - 2 * tf.matmul(flat_inputs, self.embeddings, transpose_b=True)
            + tf.reduce_sum(self.embeddings**2, axis=1)
        )
        encoding_indices = tf.argmin(distances, axis=1)
        quantized = tf.nn.embedding_lookup(self.embeddings, encoding_indices)
        quantized = tf.reshape(quantized, input_shape)  # Preserve original shape
        # Commitment loss with shape preservation
        commitment_loss = self.beta * tf.reduce_mean(
            tf.square(tf.reshape(inputs - tf.stop_gradient(quantized), [-1, self.embedding_dim]))
        )
        self.add_loss(commitment_loss)
        # Straight-through estimator
        quantized = inputs + tf.stop_gradient(quantized - inputs)
        return quantized

def NFTTokenizer(input_dim, num_tokens=32, token_dim=64):
    inp = Input(shape=(input_dim,))
    x = Dense(num_tokens * token_dim, activation="relu", kernel_initializer="glorot_uniform")(inp)  # Better initialization
    x = tf.reshape(x, (-1, num_tokens, token_dim))
    x = LayerNormalization()(x)  # Added normalization
    x = VectorQuantizer(num_embeddings=CODEBOOK_SIZE, embedding_dim=token_dim)(x)
    return Model(inp, x, name="NFTTokenizer")

# ------------------------------------------------------------
# Counterfactual Relational Attention (CRA) with Multi-Level Attention
# ------------------------------------------------------------
class CRAttentionWithCounterfactual(tf.keras.layers.Layer):
    def __init__(self, num_heads=8, key_dim=64, perturbation_strength=0.05, feature_weights=None, dropout_rate=0.15, **kwargs):
        super(CRAttentionWithCounterfactual, self).__init__(**kwargs)
        self.mha_low = MultiHeadAttention(num_heads=num_heads, key_dim=key_dim)
        self.mha_high = MultiHeadAttention(num_heads=num_heads, key_dim=key_dim)
        self.norm = LayerNormalization()
        self.dropout_low = Dropout(dropout_rate)  # Added dropout
        self.dropout_high = Dropout(dropout_rate)  # Added dropout
        self.perturbation_strength = perturbation_strength
        self.feature_weights = feature_weights
        self._init_feature_weights = feature_weights is None

    def build(self, input_shape):
        if self._init_feature_weights:
            # Initialize learnable feature weights if not provided
            self.feature_weights = self.add_weight(
                shape=(input_shape[-1],),
                initializer="ones",
                trainable=True,
                name="feature_weights"
            )

    def call(self, x):
        # Add counterfactual perturbation to the input
        perturbation = tf.random.normal(shape=tf.shape(x), mean=0.0, stddev=self.perturbation_strength)
        counterfactual_input = x + perturbation
        
        # Apply feature weights to focus attention on specific features
        if self.feature_weights is not None:
            x_weighted = x * self.feature_weights
            counterfactual_input = counterfactual_input * self.feature_weights
        else:
            x_weighted = x
        # Low-level attention to capture fine-grained dependencies
        low_level_attn = self.mha_low(x_weighted, x_weighted)
        low_level_attn = self.dropout_low(low_level_attn)  # Apply dropout
        low_level_residual = self.norm(x + low_level_attn)  # Normalize with residual
        
        # High-level attention to capture broader dependencies
        high_level_attn = self.mha_high(low_level_residual, low_level_residual)
        high_level_attn = self.dropout_high(high_level_attn)  # Apply dropout
        high_level_residual = self.norm(low_level_residual + high_level_attn)  # Normalize with residual

        # Counterfactual attention for robust patterns
        counterfactual_low_level_attn = self.mha_low(counterfactual_input, counterfactual_input)
        counterfactual_low_level_attn = self.dropout_low(counterfactual_low_level_attn)
        counterfactual_low_residual = self.norm(counterfactual_input + counterfactual_low_level_attn)
        
        counterfactual_high_level_attn = self.mha_high(counterfactual_low_residual, counterfactual_low_residual)
        counterfactual_high_level_attn = self.dropout_high(counterfactual_high_level_attn)
        counterfactual_high_residual = self.norm(counterfactual_low_residual + counterfactual_high_level_attn)

        # Combine original and counterfactual outputs
        output = self.norm(high_level_residual + counterfactual_high_residual)
        return output

# ------------------------------------------------------------
# Build Classifier Model (GC-Mixer + CRA with Novel Enhancements)
# ------------------------------------------------------------

# Input Dimension
input_dim = X.shape[1]  # Ensure X is defined

# Tokenizer for feature tokenization
tokenizer = NFTTokenizer(input_dim, num_tokens=SEQ_TOKENS, token_dim=TOKEN_DIM)

inp = Input(shape=(input_dim,))
x = tokenizer(inp)

# ------------------------------------------------------------
# Squeeze-and-Excitation (SE) Block to Recalibrate Features
# ------------------------------------------------------------
def se_block(input_tensor, ratio=16):
    filters = input_tensor.shape[-1]
    se = GlobalAveragePooling1D()(input_tensor)
    se = Dense(filters // ratio, activation='relu', kernel_initializer='glorot_uniform')(se)
    se = Dense(filters, activation='sigmoid', kernel_initializer='glorot_uniform')(se)
    se = tf.expand_dims(se, axis=1)
    se = LayerNormalization()(se)
    return Multiply()([input_tensor, se])

# ------------------------------------------------------------
# Gated Convolutional Mixer (GC-Mixer)
# ------------------------------------------------------------
x = Conv1D(MIXER_CHANNELS, kernel_size=3, padding="same", kernel_initializer="glorot_uniform")(x)
x = BatchNormalization()(x)
x = ReLU()(x)  # Apply activation after BatchNormalization
x = se_block(x)
gating = Conv1D(MIXER_CHANNELS, kernel_size=1, activation="sigmoid", kernel_initializer="glorot_uniform")(x)
x = Multiply()([x, gating])
x = BatchNormalization()(x)

# ------------------------------------------------------------
# Counterfactual Relational Attention (CRA)
# ------------------------------------------------------------
x = CRAttentionWithCounterfactual(num_heads=CRA_HEADS, key_dim=CRA_KEYDIM, perturbation_strength=0.05, dropout_rate=DROPOUT)(x)

# ------------------------------------------------------------
# Temporal Attention Mechanism
# ------------------------------------------------------------
class TemporalAttention(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super(TemporalAttention, self).__init__(**kwargs)
        self.dropout = Dropout(DROPOUT)

    def build(self, input_shape):
        self.units = input_shape[-1]
        self.attention_layer = Dense(self.units, activation='tanh', kernel_initializer='glorot_uniform')

    def call(self, inputs):
        attention_weights = self.attention_layer(inputs)
        attention_weights = tf.nn.softmax(attention_weights, axis=1)
        attention_weights = self.dropout(attention_weights)
        weighted_sum = tf.reduce_sum(inputs * attention_weights, axis=1)
        return weighted_sum

x = TemporalAttention()(x)

# ------------------------------------------------------------
# Residual Block
# ------------------------------------------------------------
# ------------------------------------------------------------
# Residual Block
# ------------------------------------------------------------
def residual_block(x, filters):
    residual = x
    
    # Ensure x is 3D before passing to Conv1D
    if len(x.shape) == 2:  # If input is 2D (batch_size, features), expand to 3D (batch_size, 1, features)
        x = tf.expand_dims(x, axis=1)  # Expanding to (batch_size, 1, features)
        residual = tf.expand_dims(residual, axis=1)  # Same for residual

    x = Conv1D(filters, kernel_size=3, padding="same", activation="relu", kernel_initializer="glorot_uniform")(x)
    x = BatchNormalization()(x)
    x = Dropout(DROPOUT)(x)
    x = Conv1D(filters, kernel_size=3, padding="same", activation="relu", kernel_initializer="glorot_uniform")(x)
    x = BatchNormalization()(x)
    x = Dropout(DROPOUT)(x)

    # Make sure residual and x have the same shape before adding
    if residual.shape[-1] != filters:
        residual = Conv1D(filters, kernel_size=1, padding="same", kernel_initializer="glorot_uniform")(residual)

    x = Add()([x, residual])  # Adding residual connection
    return x

# Apply the residual block
x = residual_block(x, MIXER_CHANNELS)


# ------------------------------------------------------------
# Global Average Pooling + Dropout + Dense Classification Layer
# ------------------------------------------------------------
x = BatchNormalization()(x)  # Added for stability
x = GlobalAveragePooling1D()(x)
x = Dropout(DROPOUT)(x)
x = Dense(128, activation="relu", kernel_initializer="glorot_uniform", kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
x = Dropout(DROPOUT)(x)
out = Dense(num_classes, activation="softmax", kernel_initializer="glorot_uniform", kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)

# Build and compile the model
model = Model(inp, out)
model.compile(loss='categorical_crossentropy',
    optimizer=tf.keras.optimizers.AdamW(learning_rate=2e-4, weight_decay=1e-4),
    metrics=['accuracy', tf.keras.metrics.Precision(name='precision'), tf.keras.metrics.Recall(name='recall'),
        tf.keras.metrics.AUC(name='auc')])
# Learning rate scheduler
lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)

# Early stopping to avoid overfitting
early_stopping = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)


