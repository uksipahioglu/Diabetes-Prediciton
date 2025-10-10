
# 🩺 Diabetes Prediction Using AdaBoost and Model Comparison

This project focuses on predicting **diabetes** using the **Pima Indians Diabetes dataset**.  
The goal is to build an effective classification model and compare the performance of **AdaBoost** with other popular machine learning algorithms.

---

## 📊 Project Overview

- **Dataset:** `diabetes.csv`  
- **Goal:** Predict whether a patient is likely to have diabetes based on medical indicators.  
- **Models Used:**
  - Logistic Regression  
  - Random Forest  
  - Support Vector Machine (SVM)  
  - K-Nearest Neighbors (KNN)  
  - AdaBoost (Base & Tuned)  

---

## ⚙️ Workflow

1. **Data Preprocessing**
   - Handled missing values (zeros replaced by median values).
   - Scaled features using `StandardScaler`.

2. **Model Training**
   - Trained multiple models for comparison.
   - Tuned AdaBoost hyperparameters using `GridSearchCV`.

3. **Evaluation**
   - Used metrics like **Accuracy**, **Confusion Matrix**, and **Classification Report**.
   - Visualized model performance with **Seaborn barplots**.

---

## 📈 Results Summary

| Model | Accuracy |
|--------|-----------|
| AdaBoost (Tuned) | 0.81 |
| Random Forest | 0.79 |
| SVM | 0.77 |
| Logistic Regression | 0.76 |
| KNN | 0.72 |

> 🧠 AdaBoost (Tuned) achieved the best overall performance in predicting diabetes.

---

## 📦 Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

---

## 🚀 How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/YOUR_USERNAME/diabetes-prediction-adaboost.git
   ```
2. Navigate into the project folder:
   ```bash
   cd diabetes-prediction-adaboost
   ```
3. Run the script:
   ```bash
   python "Diabetes Prediction Using AdaBoost and Model Comparison.py"
   ```

---

## 📉 Example Visualization

The project includes visual comparisons of model performance using bar plots:

![Example Output](https://user-images.githubusercontent.com/your-screenshot-link.png)

---

## 👨‍💻 Author

**Umut Kıvanç**  
📧 Contact: [your-email@example.com]  
📍 Project Type: Machine Learning / Classification  
