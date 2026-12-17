# Spam Email Detection Using Naive Bayes

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Step 1: Create sample email dataset
emails = [
    "Congratulations! You have won a free lottery",
    "Win a free iPhone now",
    "Claim your cash prize today",
    "You have won a free gift",
    "Click here to get your reward",
    "Urgent! Claim your free money",
    "Get a free vacation now",
    "You are selected for a cash prize",
    "Earn money fast from home",
    "Limited offer! Buy now",
    "Congratulations you are a winner",
    "Free entry in our lucky draw",
    "Let's meet tomorrow",
    "Please send me the notes",
    "Are you coming to college?",
    "Your assignment is due tomorrow",
    "Can we talk later?",
    "Please call me when you are free",
    "The meeting is scheduled for Monday",
    "Don't forget to bring your book",
    "I will send you the project file",
    "Thank you for your help",
    "What is your class timing?",
    "See you at college"
]

# Step 2: Assign labels
labels = [
    "Spam", "Spam", "Spam", "Spam",
    "Spam", "Spam", "Spam", "Spam",
    "Spam", "Spam", "Spam", "Spam",
    "Not Spam", "Not Spam", "Not Spam",
    "Not Spam", "Not Spam", "Not Spam",
    "Not Spam", "Not Spam", "Not Spam",
    "Not Spam", "Not Spam", "Not Spam"
]

# Step 3: Convert text into numerical data
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

# Step 4: Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, labels, test_size=0.25, random_state=42, stratify=labels
)

# Step 5: Train Naive Bayes model
model = MultinomialNB()
model.fit(X_train, y_train)

# Step 6: Test the model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("SPAM EMAIL DETECTION SYSTEM")
print("--------------------------------")
print("Algorithm: Naive Bayes")
print("Model Accuracy:", round(accuracy * 100, 2), "%")
print("--------------------------------")

# Step 7: Take email input from user
while True:
    email = input("\nEnter an email (or type exit): ")

    if email.lower() == "exit":
        print("Thank you for using Spam Detection System!")
        break

    # Convert email into numerical form
    email_vector = vectorizer.transform([email])

    # Predict email category
    prediction = model.predict(email_vector)[0]

    print("Prediction:", prediction)

    if prediction == "Spam":
        print("Warning! This email may be spam.")
    else:
        print("This email appears to be legitimate.")

# Step 8: Display classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
