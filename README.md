# TRACE

This repository contains Python implementations for preprocessing TRACE



## Repository contents

|File|Description|
|-|-|
|`N-BaIoT-Preprocessing.py`|Loads and preprocesses the N-BaIoT data, maps traffic labels to class IDs, removes invalid/duplicate rows, splits the data, scales features, and one-hot encodes labels.|
|`ToN-IoT-Preprocessing.py`|Combines the ToN-IoT CSV files, samples the combined data, encodes selected categorical fields, prepares labels, and creates training, validation, and test sets.|
|`XIIoT-ID-Preprocessing.py`|Preprocesses the X-IIoTID data, removes selected columns and invalid/duplicate rows, encodes fields and labels, and prepares the data splits.|
|`Model.py`|Defines the model components, including the Neural Flow Tokenizer, Gated Convolutional Mixer, Counterfactual Relational Attention, and Temporal Attention.|
|`Training and Evaluation.py`|Trains the model and evaluates it.|
|`LIME-Explainability.py`|Generates local feature explanations with LIME and visualizes feature contributions.|
|`CRA-Explainability.py`|Analyzes original and counterfactual attention representations and creates attention-shift visualizations and summary metrics.|
|`requirements.txt`|Lists the Python dependencies.|

## 

## Method overview

The implementation is organized into the following stages:

1. **Dataset preprocessing:** Clean the selected dataset, handle missing and infinite values, remove duplicate records, encode labels/features where applicable, and scale the input features.
2. **Feature tokenization:** The Neural Flow Tokenizer (NFT) maps input features into tokens using a vector-quantization-style layer.
3. **Feature mixing:** The Gated Convolutional Mixer (GC-Mixer) uses convolutional and gating operations. A squeeze-and-excitation block is also included in the model definition.
4. **Counterfactual attention:** The Counterfactual Relational Attention (CRA) component processes the original representation and a perturbed counterfactual representation, then combines their outputs.
5. **Temporal aggregation and classification:** A temporal attention component aggregates token representations before the classification layers.
6. **Training and evaluation:** The training/evaluation code reports classification metrics and produces ROC and confusion-matrix visualizations.
7. **Explainability:** LIME provides local feature-contribution explanations. CRA analysis code compares original and counterfactual attention representations and visualizes attention shifts.

## 

## Running the code

1. Select the dataset and run its preprocessing code.
2. Make the prepared data variables available to the model definition.
3. Run `Model.py` to define/build the model and its custom layers.
4. Run `Training and Evaluation.py` after the model, optimizer, callbacks, and prepared data have been initialized.
5. Run `CRA-Explainability.py` after the trained model, tokenizer, test data, and CRA layer definitions are available. *(Note: CRA scripts are specific to N-BaIoT dataset)*
6. Run `LIME-Explainability.py` after the trained model and test data are available.



## Reproducibility

The model code sets a random seed (`42`) for Python hash behavior, NumPy, and TensorFlow. For reproducible experiments, record the dataset sample details, preprocessing configuration, software environment, and any changes to the supplied scripts. GPU availability and hardware/software configuration can also affect execution and numerical results.

## 

## Important implementation notes

* CRA scripts are specific to N-BaIoT dataset.
* Update all dataset paths before execution; the current paths refer to a local Windows machine.
* Keep the preprocessing and label mapping consistent with the dataset being used.
* The training/evaluation and explainability scripts expect variables and objects created elsewhere. Initialize or load them before running those scripts.
* The CRA explainability script expects a trained model and a CRA layer instance. Its plotting sections also use objects such as `model`, `tokenizer`, `x\_test`, and attention maps that must already exist.
* The supplied LIME code assumes that the feature names, test samples, and prediction function correspond to the trained model's input representation.
* Review the class-name lists in the evaluation and explainability scripts when switching between datasets.
* The dependency versions are a recommended compatible environment based on the imports in the supplied scripts; they have not been verified by executing the complete end-to-end experiments.

## 

## License

No license was specified in the supplied files. Add a `LICENSE` file before distributing or reusing this repository. Without a license, standard copyright restrictions apply.

