<div align="center">

# Deep Learning — PR 1
### Adult Income Prediction using Artificial Neural Networks (MLP)

**Red & White Skill Education**  
**Subject:** Deep Learning &nbsp;|&nbsp; **Project:**
[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-D00000?logo=keras&logoColor=white)](https://keras.io/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

*A binary classification project that predicts whether an individual's annual income is above $50K using a Multi-Layer Perceptron (MLP).*

</div>

---

## Project Overview

This project explores how the main building blocks of deep learning affect an Artificial Neural Network (ANN) on structured tabular data. Using the **Adult Income (Census Income) Dataset**, the model learns from demographic and employment-related features to classify income into two categories:

- `0` — Income is `<=50K`
- `1` — Income is `>50K`

The project follows a sequence of controlled experiments. Each experiment changes a specific model component and compares its effect on training behaviour and minority-class performance.

## Dataset

| Detail | Information |
|---|---|
| Dataset | Adult Income Dataset (Census Income) |
| Source | UCI Machine Learning Repository |
| Records | 48,842 |
| Input features | 14 original input features |
| Target | `income` |
| Task | Binary classification |
| Classes | `<=50K` and `>50K` |

**Download the dataset:**

- [UCI Machine Learning Repository — Adult Dataset](https://archive.ics.uci.edu/dataset/2/adult)
- [Kaggle — Adult Income Dataset](https://www.kaggle.com/datasets/wenruliu/adult-income-dataset)

Place the downloaded, merged dataset file named `adult.csv` in the project directory before running the notebook.

## Project Objectives

- Understand the working of a Multi-Layer Perceptron for tabular classification.
- Compare ReLU, Tanh, Sigmoid and ELU activation functions.
- Study Glorot, He and zero weight initialisation.
- Compare Binary Cross-Entropy, Mean Squared Error, Weighted BCE and Focal Loss.
- Understand Batch Normalization and its effect on training.
- Compare optimizers and learning-rate behaviour.
- Evaluate models using metrics that reflect the imbalanced target classes.

## Technologies & Libraries

| Tool / Library | Purpose |
|---|---|
| Python 3.x | Programming language |
| Jupyter Notebook | Experiment development and execution |
| TensorFlow 2.x / Keras | ANN construction and training |
| Pandas | Data loading and manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Preprocessing, splitting and evaluation |
| Matplotlib | Data and model visualizations |
| Seaborn | Statistical visualizations |

## Project Workflow

1. Load and inspect `adult.csv`.
2. Clean string columns and handle missing values.
3. Remove redundant or non-predictive columns.
4. Encode the target and explore the dataset.
5. One-hot encode categorical features and scale numeric features.
6. Split the data into stratified training and testing sets.
7. Build and train the baseline MLP.
8. Run activation, initialisation, loss, Batch Normalization and optimizer experiments.
9. Compare model performance and evaluate the final combined model.

## Data Preprocessing

The notebook applies the following preprocessing steps:

- Strip leading and trailing whitespace from string columns.
- Replace `?` with `NaN` and inspect missing values.
- Drop rows containing missing values, as specified in the project definition.
- Drop `fnlwgt` because it is a census sampling weight, not a predictive demographic feature.
- Drop `education` and retain the numeric `education.num` column.
- Encode `income` as `0` for `<=50K` and `1` for `>50K`.
- Apply `pd.get_dummies(drop_first=True)` to categorical input features.
- Apply `StandardScaler` to numeric columns only; do not scale one-hot encoded binary columns.
- Use a stratified 80/20 train-test split with `random_state=42`.

The target distribution is approximately **75% `<=50K` and 25% `>50K`**. Therefore, accuracy alone may hide poor performance on the `>50K` class. Precision, Recall and F1-score for class `1` are also important evaluation metrics.

## Deep Learning Topics Covered

### 1. Multi-Layer Perceptron (MLP)

A reusable `build_ann()` function is used to create configurable Keras Sequential models. The baseline architecture contains two hidden Dense layers and one sigmoid output neuron:

`Input → Dense(128, ReLU) → Dense(64, ReLU) → Dense(1, Sigmoid)`

A sigmoid output is used because this is a binary classification problem and the output represents the probability of the positive class.

### 2. Activation Functions

The hidden-layer activation functions compared in this project are:

- **ReLU:** commonly used in hidden layers; can produce dead neurons when units remain inactive.
- **Tanh:** produces zero-centred outputs in the range `(-1, 1)`.
- **Sigmoid:** produces outputs in the range `(0, 1)` and can contribute to vanishing gradients in hidden layers.
- **ELU:** permits small negative outputs and can reduce the dead-neuron problem associated with ReLU.

The experiments include activation comparison, ReLU activation diagnostics and sigmoid gradient-flow analysis.

### 3. Weight Initialization

The following initialisation methods are compared:

- Glorot Uniform
- Glorot Normal
- He Uniform
- He Normal
- Zeros

The experiment studies convergence behaviour and demonstrates why zero initialisation causes a symmetry problem in a neural network.

### 4. Loss Functions

The project compares four loss approaches:

- **Binary Cross-Entropy (BCE):** the standard loss for binary classification.
- **Mean Squared Error (MSE):** included as a comparison to study its behaviour on a classification task.
- **Weighted Binary Cross-Entropy:** uses class weights to give greater importance to the minority class.
- **Focal Loss:** reduces the contribution of easy examples and focuses more on difficult examples.

Class-1 Precision, Recall and F1-score are considered when comparing these loss functions.

### 5. Batch Normalization

Batch Normalization is added to the hidden layers to normalise intermediate activations during training. The project compares models with and without Batch Normalization, tests its position relative to the activation function, and inspects learned gamma and beta parameters.

### 6. Optimizers

The optimizer experiments include:

- Stochastic Gradient Descent (SGD)
- SGD with Momentum
- RMSprop
- Adam
- Explicitly configured Adam

Learning-rate sensitivity is also examined for SGD and Adam. The final model uses the strongest configuration identified through the experiments.

## Reusable `build_ann()` Function

The notebook uses a common function to keep experiments consistent and change one configuration at a time.

| Parameter | Description | Default / Baseline |
|---|---|---|
| `input_dim` | Number of input features after encoding | `X_train.shape[1]` |
| `hidden_units` | Number of neurons in hidden layers | `[128, 64]` |
| `activation` | Hidden-layer activation function | `relu` |
| `initializer` | Kernel weight initializer | `glorot_uniform` |
| `use_batch_norm` | Whether to add Batch Normalization | `False` |
| `optimizer` | Model optimizer | `adam` |
| `loss` | Training loss function | `binary_crossentropy` |

The function returns a compiled `keras.Sequential` model. The output layer uses one neuron with sigmoid activation for binary classification.

## Model Evaluation

The models are evaluated using:

| Metric | Purpose |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision (Class 1) | How many predicted `>50K` cases are correct |
| Recall (Class 1) | How many actual `>50K` cases are identified |
| F1-score (Class 1) | Balance between class-1 Precision and Recall |
| ROC-AUC | Ability to distinguish between the two classes |

A confusion matrix, classification report and ROC curve are included in the notebook. The final results should be taken from the executed notebook; no performance values are assumed in this README.

## Visualizations

Save the generated figures in the `plots/` directory. The following filenames are recommended by the project rubric.

| Plot file | Description |
|---|---|
| `eda_class_balance.png` | Target class distribution and exploratory data analysis |
| `activation_comparison.png` | Validation performance comparison of activation functions |
| `initialiser_convergence.png` | Convergence comparison of weight initializers |
| `weight_distributions.png` | Initial and trained weight distributions |
| `loss_f1_comparison.png` | Class-1 F1 comparison across loss functions |
| `batchnorm_dynamics.png` | Training dynamics with and without Batch Normalization |
| `optimiser_convergence.png` | Validation accuracy comparison of optimizers |
| `roc_curves.png` | ROC curves for selected models |
| `results_table.png` | Final model comparison table |

> Add the actual generated plot images to `plots/` and keep the filenames consistent with the links below if you want them to appear directly in this README.

### Plot Gallery

<div align="center">

**EDA — Class Balance**

<img src="plots/eda_class_balance.png" alt="Exploratory data analysis and class balance" width="85%">

**Activation Function Comparison**

<img src="plots/activation_comparison.png" alt="Activation function comparison" width="85%">

**Weight Initialisation — Convergence**

<img src="plots/initialiser_convergence.png" alt="Weight initialisation convergence" width="85%">

**Weight Distributions**

<img src="plots/weight_distributions.png" alt="Weight distributions before and after training" width="85%">

**Loss Function — F1 Comparison**

<img src="plots/loss_f1_comparison.png" alt="Loss function F1 comparison" width="85%">

**Batch Normalization Dynamics**

<img src="plots/batchnorm_dynamics.png" alt="Batch Normalization training dynamics" width="85%">

**Optimizer Convergence**

<img src="plots/optimiser_convergence.png" alt="Optimizer convergence comparison" width="85%">

**ROC Curves**

<img src="plots/roc_curves.png" alt="ROC curves for selected models" width="85%">

**Final Results Table**

<img src="plots/results_table.png" alt="Final model results table" width="85%">

</div>

## Results

Fill this table with the **actual test-set results** produced by your notebook after running all experiments.

| Model | Test Accuracy | Precision (1) | Recall (1) | F1 (1) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline ANN | — | — | — | — | — |
| Best Activation | — | — | — | — | — |
| Best Initializer | — | — | — | — | — |
| Weighted BCE | — | — | — | — | — |
| Focal Loss | — | — | — | — | — |
| BatchNorm Model | — | — | — | — | — |
| Final Combined ANN | — | — | — | — | — |

**Final observation:** Add a short conclusion here after execution. Mention which configuration achieved the best class-1 F1-score and ROC-AUC, and which individual technique had the largest impact on minority-class performance.

## Repository Structure

```text
Deep-Learning-PR1/
│
├── DL_PR2.ipynb
├── DL_PR2.html
├── adult.csv
├── requirements.txt
├── README.md
│
└── plots/
    ├── eda_class_balance.png
    ├── activation_comparison.png
    ├── initialiser_convergence.png
    ├── weight_distributions.png
    ├── loss_f1_comparison.png
    ├── batchnorm_dynamics.png
    ├── optimiser_convergence.png
    ├── roc_curves.png
    └── results_table.png
```

`adult.csv` is the dataset file used by the notebook. If you do not intend to redistribute the dataset, download it from the source links above rather than committing it to the repository.

## Installation & Usage

### 1. Clone the repository

```bash
git clone https://github.com/your-username/your-repository-name.git
cd your-repository-name
```

### 2. Create and activate a virtual environment (recommended)

```bash
python -m venv venv
```

**Windows:**
```bash
venv\Scripts\activate
```

**macOS / Linux:**
```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the dataset

Download `adult.csv` from the UCI or Kaggle link in the Dataset section and place it in the project root.

### 5. Run the notebook

```bash
jupyter notebook DL_PR2.ipynb
```

Run all notebook cells in order. Before submission, restart the kernel and use **Restart & Run All** to confirm that the notebook executes without errors. Export the completed notebook as `DL_PR2.html`.

## Requirements

Create a `requirements.txt` file with:

```text
tensorflow>=2.12.0
scikit-learn>=1.4.0
pandas
numpy
matplotlib
seaborn
jupyter
```

## Video Explanation

The project requires a **5–10 minute** video showing both your face (picture-in-picture) and the Jupyter Notebook screen. Explain the concepts and experiments verbally.

- **Video link:** `Add your Google Drive (Anyone with the link can view) or unlisted YouTube URL here`
- **Suggested filename:** `DL_PR2_YourName_GRID.mp4`

Paste the final shareable video URL above before submitting the repository.

## Submission Checklist

- [ ] Notebook includes all seven project task sections and their explanations.
- [ ] Dataset preprocessing, EDA and stratified train-test split are complete.
- [ ] Baseline ANN and all activation, initialisation, loss, BatchNorm and optimizer experiments are included.
- [ ] Final results table contains actual metrics for 7 or more models.
- [ ] All required plots are saved in the `plots/` folder with clear names.
- [ ] Notebook runs from top to bottom after **Restart & Run All**.
- [ ] Both `DL_PR2.ipynb` and `DL_PR2.html` are included.
- [ ] `requirements.txt` is included.
- [ ] Video link is added under the Video Explanation section.
- [ ] Repository is public.
- [ ] At least 3 meaningful Git commits describe the project work.

## Suggested Git Commit Messages

```bash
git add .
git commit -m "Add data cleaning, preprocessing and EDA"

git add .
git commit -m "Build baseline ANN and activation experiments"

git add .
git commit -m "Add initialisation, loss and BatchNorm comparisons"

git add .
git commit -m "Compare optimizers and evaluate final ANN"
```

## References

- [UCI Machine Learning Repository — Adult Dataset](https://archive.ics.uci.edu/dataset/2/adult)
- [Kaggle — Adult Income Dataset](https://www.kaggle.com/datasets/wenruliu/adult-income-dataset)
- [TensorFlow Documentation](https://www.tensorflow.org/learn)
- [Keras Documentation](https://keras.io/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)

---

<div align="center">

**Developed as part of the Deep Learning PR 1 assignment**  
**Red & White Skill Education**

*Learning • Experimenting • Building Intelligent Systems*

</div>
