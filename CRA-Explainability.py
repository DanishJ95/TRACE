import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

# ---- Forward-only CRA ----
def cra_forward_only(cra_layer, x_batch):
    """Run CRA in analysis mode to extract orig vs counterfactual maps."""
    perturbation = tf.random.normal(shape=tf.shape(x_batch), mean=0.0, stddev=cra_layer.perturbation_strength)
    cf_input = x_batch + perturbation

    # Original path
    low_attn = cra_layer.mha_low(x_batch, x_batch)
    low_res = cra_layer.norm(x_batch + cra_layer.dropout_low(low_attn))
    high_attn = cra_layer.mha_high(low_res, low_res)
    orig_map = cra_layer.norm(low_res + cra_layer.dropout_high(high_attn))

    # Counterfactual path
    cf_low_attn = cra_layer.mha_low(cf_input, cf_input)
    cf_low_res = cra_layer.norm(cf_input + cra_layer.dropout_low(cf_low_attn))
    cf_high_attn = cra_layer.mha_high(cf_low_res, cf_low_res)
    cf_map = cra_layer.norm(cf_low_res + cra_layer.dropout_high(cf_high_attn))

    return orig_map, cf_map

# ---- Step 1: Pick CRA layer ----
cra_layer = None
for layer in model.layers:
    if isinstance(layer, CRAttentionWithCounterfactual):
        cra_layer = layer
        break

if cra_layer is None:
    raise ValueError("CRA layer not found!")

# -------------------------------
# Step 1: Prepare test batch
# -------------------------------
n_samples = 256
x_batch = x_test[:n_samples]

# Tokenize (output shape: [256, 16, 32])
x_batch_tokenized = tokenizer.predict(x_batch)

# -------------------------------
# Step 2: Project to match CRA expectation
# -------------------------------
proj_layer = tf.keras.layers.Dense(CRA_HEADS * CRA_KEYDIM, activation=None)

# Shape becomes (256, 16, 128)
x_batch_projected = proj_layer(x_batch_tokenized)

# -------------------------------
# Step 3: Run CRA manually
orig_maps, cf_maps, fused = cra_layer(x_batch_projected, return_maps=True)

# Convert to numpy before plotting
orig_maps_np = orig_maps.numpy()
cf_maps_np = cf_maps.numpy()

idx = 0  # pick one sample
plt.figure(figsize=(10,4))
plt.plot(orig_maps_np[idx].mean(axis=-1), label="Original Attention")
plt.plot(cf_maps_np[idx].mean(axis=-1), label="Counterfactual Attention")
plt.legend()
plt.title(f"Original vs Counterfactual Attention (Sample {idx})")
plt.xlabel("Token Index")
plt.ylabel("Mean Attention Activation")
plt.show()

import seaborn as sns

sns.heatmap(orig_maps_np[0], cmap="Blues", cbar=True)
plt.title("Original Attention (Sample 0)")
plt.show()

sns.heatmap(cf_maps_np[0], cmap="Oranges", cbar=True)
plt.title("Counterfactual Attention (Sample 0)")
plt.show()

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# ---------------------------
# Already extracted maps
# ---------------------------
# orig_maps, cf_maps = cra_forward_only(cra_layer, x_batch_tokenized)
# Shape: (batch_size, seq_len, feature_dim)

# Step 1: Mean over feature_dim
orig_mean = np.mean(orig_maps, axis=-1)   # (batch, seq_len)
cf_mean   = np.mean(cf_maps, axis=-1)     # (batch, seq_len)
diff_mean = cf_mean - orig_mean

# ---------------------------
# 1. Line plot (single sample)
# ---------------------------
idx = 0  # pick one test sample
plt.figure(figsize=(4,2))
plt.plot(orig_mean[idx], label="Original Attention", color="blue")
plt.plot(cf_mean[idx], label="Counterfactual Attention", color="orange")
plt.title(f"Original vs Counterfactual Attention for a Single Sample", fontsize=8)
plt.xlabel("Token Index", fontsize=8)
plt.ylabel("Mean Attention Activation", fontsize=8)
plt.legend(fontsize=7, loc="best", frameon=True)  # fontsize applied directly here
plt.xticks(fontsize=8)
plt.yticks(fontsize=8)
plt.legend()
plt.show()

import numpy as np
import matplotlib.pyplot as plt

# ---------------------------
# Already extracted maps
# ---------------------------
# orig_maps, cf_maps = cra_forward_only(cra_layer, x_batch_tokenized)
# Shape: (batch_size, seq_len, feature_dim)

# Step 1: Mean over feature_dim
orig_mean = np.mean(orig_maps, axis=-1)   # (batch, seq_len)
cf_mean   = np.mean(cf_maps, axis=-1)     # (batch, seq_len)

# ---------------------------
# Line plots for 10 samples
# ---------------------------
num_samples = 10
plt.figure(figsize=(10, 8))

for i in range(num_samples):
    plt.subplot(5, 2, i+1)  # 5 rows × 2 cols = 10 plots
    plt.plot(orig_mean[i], label="Original", color="blue")
    plt.plot(cf_mean[i], label="Counterfactual", color="orange")
    plt.title(f"Sample {i}", fontsize=13)
    plt.xlabel("Token Index", fontsize=10)
    plt.ylabel("Mean Attention", fontsize=10)
    #plt.legend(fontsize=7)   
    if i == 0:  # only add legend once
        plt.legend()

plt.tight_layout()
plt.savefig('10 samples differ.png', format='png', dpi=300, bbox_inches='tight')
plt.show()

diff = np.abs(orig_mean - cf_mean)   # (batch, seq_len)
mean_shift = np.mean(diff)           # overall stability measure
token_var = np.var(diff, axis=1)     # adaptivity per sample
print("Mean Shift:", mean_shift)
print("Avg Token Variance:", np.mean(token_var))

# Maximum token-level shift per sample
max_shift_per_sample = np.max(diff, axis=1)  # shape = (batch,)

# Average maximum shift across samples
avg_max_shift = np.mean(max_shift_per_sample)

print("Average Maximum Token Shift:", avg_max_shift)

# For the first sample
top_tokens = np.argsort(-diff[0])[:3]  # top 3 tokens with largest shifts
print("Top shifted tokens (sample 0):", top_tokens)

import numpy as np
import matplotlib.pyplot as plt

# ---------------------------
# Average difference across 10 samples
# ---------------------------

num_samples = 10
avg_diff = np.mean(diff_mean[:num_samples], axis=0)   # mean across samples
std_diff = np.std(diff_mean[:num_samples], axis=0)    # std deviation (optional)

plt.figure(figsize=(5,4))
plt.plot(avg_diff, color="red", label="Mean Δ-Difference")
plt.fill_between(np.arange(len(avg_diff)),
                 avg_diff - std_diff,
                 avg_diff + std_diff,
                 color="red", alpha=0.2, label="±1 Std Dev")

plt.axhline(0, color="black", linestyle="--")
plt.title("Mean Δ-Difference (Counterfactual − Original) Across 10 Samples", fontsize=7)
plt.xlabel("Token Index", fontsize=12)
plt.ylabel("Mean Attention Shift", fontsize=12)
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)
plt.legend()
plt.savefig('Average differ.png', format='png', dpi=300, bbox_inches='tight')
plt.show()

# ---------------------------
# 3. Heatmap (multiple samples with values)
# ---------------------------
num_show = 10  # number of test samples to visualize
plt.figure(figsize=(7,5))

sns.heatmap(
    diff_mean[:num_show],
    cmap="RdBu_r",
    center=0,
    annot=True,            # show values in each cell
    fmt=".3f",             # 3 decimal places
    annot_kws={"size": 7}, # smaller font for readability
    cbar_kws={'label': '|Δ Attention|'}
)

plt.title("Heatmap of Attention Shifts Across Samples", fontsize=12)
plt.xlabel("Token Index", fontsize=12)
plt.ylabel("Sample Index", fontsize=12)
plt.tight_layout()
plt.savefig('heatmap differ.png', format='png', dpi=300, bbox_inches='tight')
plt.show()


# ---------------------------
# Assuming you already have:
# diff = np.abs(orig_mean - cf_mean)  # (batch, seq_len)
# y_test = true class labels (same length as diff.shape[0])
# ---------------------------

# Label mapping (IDs -> names)
Label = {
    'Benign': 0, 'Mirai_udp': 1, 'Mirai_syn': 2, 'Mirai_ack': 3, 
    'Mirai_scan': 4, 'Gafgyt_combo': 5, 'Gafgyt_junk': 6, 'Gafgyt_scan': 7
}
id2label = {v: k for k, v in Label.items()}

# Create DataFrame with per-sample metrics
df = pd.DataFrame({
    "class": [id2label[c] for c in y_test[:diff.shape[0]]],  # convert IDs to names
    "mean_shift": np.mean(diff, axis=1),
    "max_shift": np.max(diff, axis=1)
})

# ---------------------------
# Side-by-side violin plots
# ---------------------------
sns.set_theme(style="whitegrid")

fig, axes = plt.subplots(1, 2, figsize=(14,6), sharey=False)

# Plot mean_shift
sns.violinplot(ax=axes[0], x="class", y="mean_shift", data=df,
               inner="quartile", palette="muted", cut=0)
axes[0].set_title("Per-Class Mean Attention Shifts (Stability)", fontsize=14)
axes[0].set_xlabel("Class", fontsize=14)
axes[0].set_ylabel("Mean Attention Shift", fontsize=14)
axes[0].tick_params(axis="x", rotation=30)

# Plot max_shift
sns.violinplot(ax=axes[1], x="class", y="max_shift", data=df,
               inner="quartile", palette="muted", cut=0)
axes[1].set_title("Per-Class Maximum Attention Shifts (Adaptivity)", fontsize=14)
axes[1].set_xlabel("Class", fontsize=14)
axes[1].set_ylabel("Maximum Token Shift", fontsize=14)
axes[1].tick_params(axis="x", rotation=30)

plt.tight_layout()
plt.savefig("per_class_attention_shifts.png", dpi=300, bbox_inches="tight")
plt.show()

# ---------------------------
# Violin Plot - Mean Shift (Stability)
# ---------------------------
plt.figure(figsize=(8,6))
sns.violinplot(x="class", y="mean_shift", data=df,
               inner="quartile", palette="muted", cut=0)
plt.title("Per-Class Mean Attention Shifts (Stability)", fontsize=16)
plt.xlabel("Class", fontsize=14)
plt.ylabel("Mean Attention Shift", fontsize=14)
plt.xticks(rotation=30, fontsize=12)
plt.yticks(fontsize=12)

# Format y-axis in scientific notation
plt.gca().yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1e'))

plt.tight_layout()
plt.savefig("per_class_mean_shift.png", dpi=600, bbox_inches="tight")
plt.show()

# ---------------------------
# Violin Plot - Max Shift (Adaptivity)
# ---------------------------
plt.figure(figsize=(8,6))
sns.violinplot(x="class", y="max_shift", data=df,
               inner="quartile", palette="muted", cut=0)
plt.title("Per-Class Maximum Attention Shifts (Adaptivity)", fontsize=16)
plt.xlabel("Class", fontsize=14)
plt.ylabel("Maximum Token Shift", fontsize=14)
plt.xticks(rotation=30, fontsize=12)
plt.yticks(fontsize=12)

# Format y-axis in scientific notation
plt.gca().yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1e'))

plt.tight_layout()
plt.savefig("per_class_max_shift.png", dpi=600, bbox_inches="tight")
plt.show()


# Group by class and compute mean + std
class_summary = df.groupby("class")[["mean_shift", "max_shift"]].agg(['mean', 'std'])

# Round for readability
class_summary = class_summary.round(6)
print(class_summary)
