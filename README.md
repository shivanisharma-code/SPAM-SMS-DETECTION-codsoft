📩 SMS Spam Detection using Machine Learning

This project is a machine learning-based web application that detects whether an SMS message is Spam or Legitimate (Ham). The model is trained on the UCI SMS Spam Collection Dataset using TF-IDF vectorization and compares multiple classification algorithms, including Naive Bayes, Logistic Regression, and Linear Support Vector Machine (SVM).

A simple and interactive Flask web interface allows users to enter any SMS message and instantly receive a prediction.

🚀 Features
Detects spam and legitimate SMS messages
TF-IDF text vectorization
Trained using multiple ML algorithms
Best-performing model: Linear SVM (~98.5% accuracy)
User-friendly Flask web interface
Fast real-time predictions
Model and vectorizer saved using Pickle
🛠️ Technologies Used
Python
Flask
Scikit-learn
Pandas
NumPy
TF-IDF Vectorizer
Linear Support Vector Machine (SVM)
Pickle
📊 Machine Learning Pipeline
SMS Dataset
      ↓
Text Preprocessing
      ↓
TF-IDF Vectorization
      ↓
Train/Test Split
      ↓
Model Training
(Naive Bayes | Logistic Regression | Linear SVM)
      ↓
Model Evaluation
      ↓
Web Application using Flask
      ↓
Spam / Legitimate Prediction
📈 Model Performance
Model	Accuracy
Naive Bayes	97.22%
Logistic Regression	97.04%
Linear SVM	98.48%
📂 Dataset
UCI SMS Spam Collection Dataset
Downloaded using KaggleHub
▶️ How to Run
Clone the repository.

Install the required packages:

pip install -r requirements.txt

Run the Flask application:

python app.py

Open your browser and visit:

http://127.0.0.1:5000
📸 Output

Users can enter an SMS message into the web interface, and the application instantly predicts whether it is Spam or Legitimate.
