# 💳 Loan Risk Prediction Based on Customer Behavior

<p align="center">

<img src="https://img.shields.io/badge/💳_Loan_AI-Risk_Prediction-blue?style=for-the-badge" />
<img src="https://img.shields.io/badge/🐍_Python-3.x-yellow?style=for-the-badge&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/🧠_Deep_Learning-TensorFlow-orange?style=for-the-badge&logo=tensorflow&logoColor=white" />
<img src="https://img.shields.io/badge/🌐_Streamlit-App-red?style=for-the-badge&logo=streamlit&logoColor=white" />

<br>

<img src="https://img.shields.io/badge/📊_Classification-Binary-success?style=flat-square" />
<img src="https://img.shields.io/badge/⚙️_Preprocessing-Scikit--learn-blue?style=flat-square" />
<img src="https://img.shields.io/badge/💾_Model-Saved-purple?style=flat-square" />
<img src="https://img.shields.io/badge/🚀_Status-Completed-success?style=flat-square" />

</p>

<p align="center">

## 💰 From Customer Behavior → 🧠 AI → 🛡️ Loan Risk Prediction

**An end-to-end Deep Learning project for predicting loan risk from customer financial and behavioral characteristics.**

</p>

---

## 🌟 Project Overview

**Loan Risk Prediction Based on Customer Behavior** is a binary classification project that uses customer demographic, financial, employment, ownership, and location-related information to predict whether a customer is likely to be classified as a **loan risk**.

The project implements a complete machine learning workflow:

```text
📥 Dataset
   ↓
🔍 Data Inspection
   ↓
🧹 Missing Value Handling
   ↓
🔤 Categorical Encoding
   ↓
📏 Feature Scaling
   ↓
✂️ Train / Test Split
   ↓
🧠 Deep Learning Model
   ↓
📊 Evaluation
   ↓
💾 Model Serialization
   ↓
🌐 Streamlit Dashboard
   ↓
🔮 Risk Prediction
```

---

# 🎯 Objective

The primary objective is to build a Deep Learning classification system that predicts:

```text
0 → ✅ Lower Risk
1 → ⚠️ Loan Risk
```

based on customer behavior and profile information.

> ⚠️ This project is intended for educational and experimental purposes. It should not be used as the sole basis for real-world lending decisions.

---

# 📊 Dataset

The dataset is downloaded using **KaggleHub** from the:

`subhamjain/loan-prediction-based-on-customer-behavior`

dataset.

The prediction target is:

```text
🎯 Risk_Flag
```

---

# 👤 Customer Features

The model works with **12 input features**:

| 🔢 Feature             | 📌 Description         |
| ---------------------- | ---------------------- |
| 🆔 `Id`                | Customer identifier    |
| 💰 `Income`            | Annual income          |
| 🎂 `Age`               | Customer age           |
| 💼 `Experience`        | Work experience        |
| 💍 `Married/Single`    | Marital status         |
| 🏠 `House_Ownership`   | House ownership status |
| 🚗 `Car_Ownership`     | Car ownership status   |
| 👔 `Profession`        | Customer profession    |
| 🏙️ `CITY`             | City of residence      |
| 🗺️ `STATE`            | State of residence     |
| 💼 `CURRENT_JOB_YRS`   | Years in current job   |
| 🏠 `CURRENT_HOUSE_YRS` | Years in current house |

### 🎯 Target

`Risk_Flag`

A binary target representing the loan-risk classification.

---

# 🧬 Machine Learning Pipeline

```mermaid
flowchart TD

A[📥 Kaggle Dataset] --> B[🐼 Load Data]

B --> C[🔍 Dataset Inspection]

C --> D{❓ Missing Values?}

D -->|Yes| E[🧹 Imputation]
D -->|No| F[⚙️ Continue Processing]

E --> F

F --> G[🔤 Encode Categorical Features]

G --> H[📏 Standardize Numerical Features]

H --> I[🎯 Separate X and y]

I --> J[✂️ 80/20 Train-Test Split]

J --> K[🧠 Neural Network]

K --> L[🏋️ Model Training]

L --> M[📊 Evaluation]

M --> N[💾 Save Model & Preprocessors]

N --> O[🌐 Streamlit Dashboard]

O --> P[👤 Customer Input]

P --> Q[🔮 Risk Prediction]
```

---

# 🧹 Data Preprocessing

The project uses several preprocessing techniques to transform raw customer data into model-ready features.

## 1️⃣ Missing Value Imputation

### 🔢 Numerical Features

Missing numerical values are filled using the **mean**.

```text
Missing Numerical Value
          ↓
    Mean Imputation
          ↓
     Clean Feature
```

### 🔤 Categorical Features

Missing categorical values are filled using the **most frequent value**.

```text
Missing Category
       ↓
Most Frequent Value
       ↓
   Clean Category
```

---

# 🔤 Categorical Encoding

Categorical columns are transformed using `LabelEncoder`.

Encoded features include:

```text
💍 Married/Single
🏠 House_Ownership
🚗 Car_Ownership
👔 Profession
🏙️ CITY
🗺️ STATE
```

The fitted encoders are saved so that the Streamlit application can apply the **same transformation** to new user inputs.

---

# 📏 Feature Scaling

Numerical features are standardized using:

```python
StandardScaler()
```

Numerical features include:

```text
🆔 Id
💰 Income
🎂 Age
💼 Experience
💼 CURRENT_JOB_YRS
🏠 CURRENT_HOUSE_YRS
```

The fitted scaler is saved as:

```text
fitted_scaler.joblib
```

---

# 🧠 Deep Learning Architecture

The project uses a **feed-forward neural network** for binary classification.

```text
                 👤 CUSTOMER DATA
                       │
                       ▼
          ┌─────────────────────────┐
          │ 📊 12 Input Features    │
          └────────────┬────────────┘
                       │
                       ▼
          ┌─────────────────────────┐
          │ 🧠 Dense Layer          │
          │      64 Neurons         │
          │      ReLU               │
          └────────────┬────────────┘
                       │
                       ▼
          ┌─────────────────────────┐
          │ 🧠 Dense Layer          │
          │      32 Neurons         │
          │      ReLU               │
          └────────────┬────────────┘
                       │
                       ▼
          ┌─────────────────────────┐
          │ 🎯 Output Layer         │
          │       1 Neuron          │
          │      Sigmoid            │
          └────────────┬────────────┘
                       │
                       ▼
                🛡️ RISK PREDICTION
```

---

# ⚙️ Model Configuration

| 🧩 Component      | ⚙️ Configuration          |
| ----------------- | ------------------------- |
| Architecture      | Sequential Neural Network |
| Input Features    | 12                        |
| Hidden Layer 1    | 64 neurons                |
| Activation        | ReLU                      |
| Hidden Layer 2    | 32 neurons                |
| Activation        | ReLU                      |
| Output Layer      | 1 neuron                  |
| Output Activation | Sigmoid                   |
| Optimizer         | Adam                      |
| Loss Function     | Binary Crossentropy       |
| Metric            | Accuracy                  |
| Epochs            | 50                        |
| Batch Size        | 32                        |
| Validation Split  | 10%                       |

---

# 🏋️ Training Workflow

The model is trained using:

```text
🧠 Neural Network
      +
⚡ Adam Optimizer
      +
📉 Binary Crossentropy
      +
📊 Accuracy
```

Training runs for:

```text
🔄 50 Epochs
📦 Batch Size = 32
🧪 Validation Split = 10%
```

---

# 📊 Model Evaluation

The notebook evaluates the trained model using:

### 🎯 Accuracy

Measures the percentage of correctly classified customers.

### 📋 Classification Report

Provides:

* Precision
* Recall
* F1-score
* Support

### 🧩 Confusion Matrix

Visualizes:

```text
                 Predicted
              0           1
Actual 0    🟢 TN       🔴 FP

Actual 1    🔴 FN       🟢 TP
```

### 📈 Training Curves

The project visualizes:

```text
📈 Training Accuracy
📈 Validation Accuracy

📉 Training Loss
📉 Validation Loss
```

> 📌 Exact final accuracy and loss values should be added from the final notebook execution rather than using estimated values.

---

# 💾 Model Artifacts

After training, the following files are generated:

```text
📦 Model Assets
│
├── 🧠 deep_learning_model.h5
├── 📏 fitted_scaler.joblib
└── 🔤 fitted_label_encoders.joblib
```

### 🧠 Model

`deep_learning_model.h5`

Stores the trained TensorFlow/Keras neural network.

### 📏 Scaler

`fitted_scaler.joblib`

Stores the fitted `StandardScaler`.

### 🔤 Encoders

`fitted_label_encoders.joblib`

Stores the categorical feature encoders.

---

# 🌐 Streamlit Application

The project includes an interactive **Loan Risk Prediction Dashboard**.

```text
                    🌐 STREAMLIT
                         │
                         ▼
              👤 CUSTOMER DETAILS
                         │
          ┌──────────────┼──────────────┐
          ▼              ▼              ▼
       💰 Income       🎂 Age        💼 Job
          │              │              │
          └──────────────┼──────────────┘
                         ▼
                 🔤 ENCODING
                         │
                         ▼
                   📏 SCALING
                         │
                         ▼
                 🧠 DEEP LEARNING
                         │
                         ▼
                  🔮 PREDICTION
                         │
              ┌──────────┴──────────┐
              ▼                     ▼
         ✅ LOW RISK           ⚠️ LOAN RISK
```

---

# 🎛️ Dashboard Inputs

Users can enter:

### 💰 Personal & Financial

* 🆔 Customer ID
* 💵 Annual Income
* 🎂 Age
* 💼 Work Experience
* 💼 Years in Current Job
* 🏠 Years in Current House

### 🏡 Ownership

* 💍 Marital Status
* 🏠 House Ownership
* 🚗 Car Ownership

### 🌍 Customer Profile

* 👔 Profession
* 🏙️ City
* 🗺️ State

The application dynamically loads categorical options from the saved encoders.

---

# 🔄 Real-Time Prediction Flow

```mermaid
sequenceDiagram

participant U as 👤 Customer
participant S as 🌐 Streamlit
participant E as 🔤 Encoders
participant SC as 📏 Scaler
participant M as 🧠 Neural Network
participant R as 🛡️ Risk Result

U->>S: Enter customer details
S->>E: Encode categorical features
E->>SC: Send processed features
SC->>M: Scaled feature vector
M->>R: Generate probability
R->>S: Risk classification
S->>U: Display prediction
```

---

# 📁 Project Structure

```text
💳 Loan-Risk-Prediction/
│
├── 📓 loan_prediction_based_on_customer_behavior.ipynb
│
├── 🌐 app.py
│
├── 🧠 deep_learning_model.h5
│
├── 📏 fitted_scaler.joblib
│
├── 🔤 fitted_label_encoders.joblib
│
├── 📄 requirements.txt
│
└── 📖 README.md
```

---

# 🛠️ Technology Stack

| 🧰 Technology   | 🎯 Purpose                 |
| --------------- | -------------------------- |
| 🐍 Python       | Programming                |
| 🐼 Pandas       | Data Processing            |
| 🔢 NumPy        | Numerical Computing        |
| 🤖 Scikit-learn | Preprocessing & Evaluation |
| 🧠 TensorFlow   | Deep Learning              |
| 🔥 Keras        | Neural Network             |
| 💾 Joblib       | Saving Preprocessors       |
| 🌐 Streamlit    | Interactive Dashboard      |
| 📊 Matplotlib   | Visualization              |
| ☁️ Google Colab | Development                |
| 📦 KaggleHub    | Dataset Download           |

---

# 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/<your-username>/Loan-Risk-Prediction.git

cd Loan-Risk-Prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Example:

```txt
pandas
numpy
scikit-learn
tensorflow
keras
joblib
matplotlib
streamlit
kagglehub
pyngrok
```

---

# ▶️ Run the Streamlit Application

Make sure these files are available:

```text
🧠 deep_learning_model.h5
📏 fitted_scaler.joblib
🔤 fitted_label_encoders.joblib
🌐 app.py
```

Then run:

```bash
streamlit run app.py
```

The application will open through the Streamlit local URL.

---

# ☁️ Google Colab Deployment

The notebook demonstrates running Streamlit through Google Colab and exposing it using ngrok.

```text
☁️ Google Colab
      │
      ▼
📓 Execute Notebook
      │
      ▼
🧹 Preprocess Data
      │
      ▼
🧠 Train Neural Network
      │
      ▼
💾 Save Artifacts
      │
      ▼
🌐 Start Streamlit
      │
      ▼
🔗 ngrok Tunnel
      │
      ▼
🌍 Public Prediction Dashboard
```

---

# 🔐 Security Warning

### ⚠️ IMPORTANT

Never publish API keys or authentication tokens inside a public GitHub repository.

The notebook currently contains an **ngrok authentication token**.

Before publishing:

```text
❌ Exposed Token
       ↓
🔄 Revoke / Rotate Token
       ↓
🔐 Store Secret Securely
       ↓
✅ Push Safe Code
```

Use environment variables or secret management instead:

```python
import os

NGROK_AUTH_TOKEN = os.environ["NGROK_AUTH_TOKEN"]
```

**If the token in the notebook is active, revoke it immediately before pushing the notebook publicly.**

---

# 📚 What I Learned

This project provided practical experience with:

### 📊 Data Science

* Dataset inspection
* Missing-value analysis
* Numerical and categorical preprocessing

### ⚙️ Machine Learning

* Train-test splitting
* Label encoding
* Feature standardization
* Binary classification

### 🧠 Deep Learning

* TensorFlow/Keras
* Dense neural networks
* ReLU activation
* Sigmoid classification
* Binary crossentropy
* Model training

### 📈 Evaluation

* Accuracy
* Classification report
* Confusion matrix
* Training/validation curves

### 🌐 Deployment

* Streamlit
* Model serialization
* Preprocessor serialization
* Real-time prediction interface

---

# 🔮 Future Roadmap

## 🧠 Model Improvements

* [ ] 🔍 Hyperparameter tuning
* [ ] 🔄 Cross-validation
* [ ] 🌳 Random Forest comparison
* [ ] ⚡ Gradient Boosting comparison
* [ ] 🚀 XGBoost comparison
* [ ] 🧠 Neural Network optimization
* [ ] 📊 ROC-AUC analysis
* [ ] 🎯 Precision-Recall analysis
* [ ] 🔎 Feature importance
* [ ] ⚖️ Class imbalance analysis

## 🌐 Application Improvements

* [ ] 🎨 Advanced dashboard UI
* [ ] 📊 Risk probability visualization
* [ ] 📈 Customer risk analytics
* [ ] 📋 Prediction history
* [ ] 📥 Downloadable reports
* [ ] 🔐 Authentication
* [ ] ☁️ Cloud deployment
* [ ] 📱 Mobile-friendly interface

---

# 🚀 Version 2.0 Vision

```text
                    💳 LOAN AI
                       │
       ┌───────────────┼───────────────┐
       ▼               ▼               ▼
   👤 CUSTOMER      🧠 AI MODEL      📊 ANALYTICS
      PROFILE           │               │
       │                │               │
       └────────────────┼───────────────┘
                        ▼
                🛡️ RISK INTELLIGENCE
                        │
              ┌─────────┼─────────┐
              ▼         ▼         ▼
           🔴 HIGH    🟡 MEDIUM   🟢 LOW
             RISK       RISK       RISK
```

---

# ⚠️ Responsible AI Note

Loan-risk prediction can influence important financial decisions.

This project is a **learning and demonstration project**, not a production credit-scoring system.

Real-world deployment would require:

* 🔐 Strong data security
* ⚖️ Fairness and bias testing
* 🔍 Model explainability
* 🧑‍⚖️ Regulatory compliance
* 📊 Continuous model monitoring
* 🛡️ Responsible AI governance

---

# 🏆 Project Status

```text
📥 Dataset Collection       ✅
🔍 Data Inspection          ✅
🧹 Data Preprocessing       ✅
🔤 Categorical Encoding     ✅
📏 Feature Scaling          ✅
🧠 Deep Learning Model      ✅
🏋️ Model Training           ✅
📊 Model Evaluation         ✅
💾 Model Serialization      ✅
🌐 Streamlit Dashboard      ✅
🚀 Advanced Optimization    🔄
```

### 🟢 Status: Completed Baseline Deep Learning System

---

# 👨‍💻 Author

## **Aravind**

🎓 AI & Data Science Student
🧠 Machine Learning Enthusiast
🤖 Deep Learning Developer
📊 Data Science Explorer
💻 Building AI-powered applications
🚀 Turning ideas into working systems

---

# ⭐ Support The Project

If you found this project useful:

⭐ **Star** the repository
🍴 **Fork** the project
🐛 **Report** issues
💡 **Suggest** improvements
🔗 **Share** the project

---

<p align="center">

## 💳 Customer Data → 🧠 AI → 🛡️ Risk Intelligence

### **Building practical AI systems for real-world problems.** 🚀

⭐ **Star the repository if you found it interesting!** ⭐

</p>
