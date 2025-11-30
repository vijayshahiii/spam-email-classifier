📧 Spam Email Classifier

A Machine Learning project that classifies emails as Spam (0) or Ham (1) using TF-IDF Vectorization and Logistic Regression.

🚀 Project Overview

This project builds an ML model to detect spam emails.
It includes:

Data preprocessing

Converting text to numbers using TF-IDF

Training a Logistic Regression model

Testing with custom email input

Evaluating model accuracy

📂 Dataset

The dataset must contain two columns:

Column	Description
Messages	The email/message text
Category	ham or spam

Example:

Messages,Category
"Congratulations! You won a prize!",spam
"Are we meeting today?",ham

🧹 1. Data Cleaning
import pandas as pd

df = pd.read_csv("mail_data.csv")
df_null = df.where((pd.notnull(df)), '')

🔢 2. Label Encoding

Ham → 1
Spam → 0

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
df['Category'] = le.fit_transform(df['Category'])

🧮 3. Feature Extraction using TF-IDF
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(stop_words='english')
x = tfidf.fit_transform(df['Messages'])
y = df['Category']

✂️ 4. Split the Dataset
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

🤖 5. Model Training
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()
model.fit(x_train, y_train)

📊 6. Model Evaluation
from sklearn.metrics import accuracy_score

y_pred = model.predict(x_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

🧪 7. Test With Custom Email
input_mail = ["Congratulations! You won a $1000 gift card! Click here!"]
input_mail_transformed = tfidf.transform(input_mail)

prediction = model.predict(input_mail_transformed)

if prediction[0] == 0:
    print("SPAM")
else:
    print("HAM")

🛠️ Technologies Used

Python

Pandas

NumPy

Scikit-Learn

TF-IDF Vectorizer

📌 Project Structure
├─ mail_data.csv
├─ spam_classifier.py
├─ README.md

⭐ Future Improvements

Use NLP preprocessing (stemming/lemmatization)

Try Naive Bayes

Deploy using Flask/Streamlit
