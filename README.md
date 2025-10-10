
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
  - AdaBoost  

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
| AdaBoost (Tuned) | 0.766234 |
| Logistic Regression | 0.753247 |
| SVM | 0.727273 |
| Random Forest | 0.720779 |
| KNN | 0.694805 |

> 🧠 AdaBoost achieved the best overall performance in predicting diabetes.

---

## 📦 Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

---

## 🚀 How to Run

1. Clone the repository:
   ```bash
   !git clone https://github.com/uksipahioglu/Diabetes-Prediciton.git
   ```
2. Navigate into the project folder:
   ```bash
   cd Diabetes-Prediction
   ```
3. Run the script:
   ```bash
   python "Diabetes Prediction.py"
   ```

---

## 📊 Model Performance Visualization

Below is the Accuracy Score comparison between different models:

![Model Accuracy Comparison](https://github.com/uksipahioglu/Diabetes-Prediciton/blob/main/Diabetes-Prediciton/diabete_graphic.png)

---

## 👨‍💻 Author

**Umut Kıvanç Sipahioğlu**  
📧 Contact: [uk.sipahioglu22@gmail.com]  
📍 Project Type: Machine Learning / Classification  
