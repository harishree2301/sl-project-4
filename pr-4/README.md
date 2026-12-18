# 🚨 Message Intelligence System

## 📌 Project Overview

The **Message Intelligence System** is a supervised Machine Learning project that classifies message profiles as **Legitimate (0)** or **Spam (1)**. It follows the assignment workflow and compares three types of classifiers: distance-based K-Nearest Neighbors (KNN), margin-based Support Vector Machine (SVM), and probability-based Naive Bayes.

The project uses message-related numerical features such as message length, special-character count, URL count, keyword frequency, sender activity, and time-based information.

> **Dataset transparency:** No original Excel dataset was supplied with the assignment. Therefore, `data/message_intelligence.csv` is a reproducible illustrative synthetic dataset generated for this project. It is suitable for practicing the workflow, but it is not real SMS data and its evaluation scores must not be presented as real-world performance.

## 🎯 Project Objectives
- Classify message profiles into Legitimate and Spam categories.
- Understand conditional probability and Bayes' Theorem.
- Implement KNN, SVM, and Naive Bayes.
- Compare models using Accuracy, Precision, Recall, F1 Score, and AUC.
- Inspect confusion matrices and classification errors.
- Demonstrate a simple Streamlit prediction interface.

## 🛠️ Technologies & Libraries
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib, Jupyter Notebook, and Streamlit.

## ⚙️ Detailed Project Working

### 1. Data Loading & Understanding 🔍
The CSV file is loaded with Pandas. The notebook checks its shape, data types, missing values, and target distribution. This helps understand the dataset before training.

### 2. Data Preprocessing 🧹
The input columns are separated from `Spam_Label`. The data is split into training and testing sets using stratification so both sets retain a similar class proportion. Missing values are handled using a median imputer. StandardScaler is used in KNN and SVM pipelines because these algorithms are sensitive to feature scales.

### 3. K-Nearest Neighbors (KNN) 📍
KNN classifies a record by looking at the closest training records. The notebook tries several values of K and compares their scores. It also reviews the confusion matrix to understand incorrect predictions.

### 4. Support Vector Machine (SVM) ⚙️
Two SVM models are trained: a linear-kernel model and an RBF-kernel model. The linear kernel searches for a straight separating boundary, while RBF can represent a more flexible boundary. Scaling is included in the pipeline.

### 5. Naive Bayes & Probability 🧮
Gaussian Naive Bayes estimates class probabilities using feature distributions. The notebook also demonstrates Bayes' Theorem manually with the event that a message profile contains at least one URL. The manual example helps connect probability concepts with the model.

### 6. Model Comparison & Evaluation 📊
All models are compared using Accuracy, Precision, Recall, F1 Score, and AUC. Confusion matrices show true and incorrect predictions. Precision and Recall are both important: false positives can incorrectly flag legitimate messages, while false negatives can allow spam messages to pass.

### 7. Model Saving & Deployment 🚀
The notebook saves the selected model and feature order in the `models` folder. The Streamlit app loads those files, accepts feature values, and displays a predicted category and estimated spam probability.

## 📁 Project Files
- `data/message_intelligence.csv` – Illustrative synthetic dataset in CSV format.
- `Message_Intelligence_System.ipynb` – Complete practical notebook.
- `app.py` – Streamlit application.
- `models/` – Saved model files created after running the notebook.
- `requirements.txt` – Required Python libraries.
- `README.md` – Project documentation.

## ▶️ How to Run

### Step 1: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Open and run the notebook
Open `Message_Intelligence_System.ipynb` in Jupyter Notebook or VS Code and run all cells from top to bottom. The final cells save the model files into `models/`.

### Step 3: Start the Streamlit app
```bash
streamlit run app.py
```

## 🏆 Conclusion
This project demonstrates the supervised-learning process from data understanding to model comparison and a simple application. KNN, SVM, and Naive Bayes are evaluated with multiple metrics rather than accuracy alone. Since the included data is synthetic, the project is a learning demonstration; real-world use requires a real, representative dataset and fresh validation.

## 📚 Dataset Reference
The assignment's requested feature structure is followed using a synthetic CSV because no Excel source file was provided. For a real-message extension, the UCI SMS Spam Collection is a public dataset of labelled SMS messages: https://archive.ics.uci.edu/dataset/228/sms+spam+collection

**Developed using Python, Supervised Machine Learning & Streamlit ❤️**
