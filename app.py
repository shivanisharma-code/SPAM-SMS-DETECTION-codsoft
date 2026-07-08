from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load saved model and vectorizer
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    message = request.form["message"]

    transformed_message = vectorizer.transform([message])

    prediction = model.predict(transformed_message)[0]

    if prediction == 1:
        result = "🚨 Spam Message"
    else:
        result = "✅ Legitimate Message"

    return render_template(
    "index.html",
    prediction=result,
    user_message=message
)


if __name__ == "__main__":
    app.run(debug=True)