import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# -------------------------------
# 1. PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="SpamGuard AI",
    page_icon="🛡️",
    layout="centered"
)

# -------------------------------
# 2. CUSTOM DESIGN
# -------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #101B32;
    color: white;
}
h1, h2, h3, p, label {
    color: white !important;
}
.main-title {
    text-align: center;
    font-size: 38px;
    font-weight: bold;
    color: #4ADE80;
}
.subtitle {
    text-align: center;
    color: #CBD5E1;
    font-size: 16px;
}
.stButton>button {
    background-color: #16A34A;
    color: white;
    width: 100%;
    border-radius: 10px;
    height: 48px;
    font-weight: bold;
}
.stButton>button:hover {
    background-color: #15803D;
    color: white;
}
.result-box {
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    font-size: 24px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------
# 3. EMAIL DATASET
# -------------------------------

emails = [
    "Win a free lottery prize now",
    "Congratulations you won cash",
    "Claim your free gift today",
    "Click here to win money",
    "You have won an iPhone",
    "Get a free vacation now",
    "Limited offer buy now",
    "Earn money fast from home",
    "Claim your lottery reward",
    "You are a lucky winner",
    "Free entry in lucky draw",
    "Urgent claim your cash prize",
    "Congratulations free shopping voucher",
    "Get rich quickly with this offer",
    "Exclusive offer click here",
    "You won a special gift",
    "Free membership available now",
    "Claim your bonus today",
    "Win exciting prizes now",
    "Special discount buy immediately",

    "Please send me your notes",
    "Let's meet tomorrow",
    "How are you doing",
    "Your assignment is due tomorrow",
    "Please call me later",
    "I will send the project file",
    "Are you coming to college",
    "The meeting is on Monday",
    "Thank you for your help",
    "Please check your email",
    "See you in class tomorrow",
    "Can you share the document",
    "I will meet you at college",
    "Please submit your assignment",
    "What is your class timing",
    "Let's discuss the project",
    "Have a nice day",
    "Please send me the details",
    "I am waiting for your reply",
    "Your meeting is confirmed"
]

labels = ["Spam"] * 20 + ["Not Spam"] * 20

# -------------------------------
# 4. MACHINE LEARNING MODEL
# -------------------------------

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

X_train, X_test, y_train, y_test = train_test_split(
    X, labels,
    test_size=0.25,
    random_state=42,
    stratify=labels
)

model = MultinomialNB()
model.fit(X_train, y_train)

accuracy = accuracy_score(
    y_test, model.predict(X_test)
)

# -------------------------------
# 5. WEBSITE HEADER
# -------------------------------

st.markdown(
    '<div class="main-title">🛡️ SpamGuard AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Smart Spam Email Detection Using Machine Learning</div>',
    unsafe_allow_html=True
)

st.write("")

col1, col2 = st.columns(2)

with col1:
    st.metric("Algorithm", "Naive Bayes")

with col2:
    st.metric("Test Accuracy", f"{accuracy * 100:.1f}%")

st.divider()

# -------------------------------
# 6. EMAIL INPUT
# -------------------------------

st.subheader("📧 Analyze Your Email")

email_input = st.text_area(
    "Enter your email message below:",
    placeholder="Example: Congratulations! You won a free prize...",
    height=150
)

# -------------------------------
# 7. PREDICTION
# -------------------------------

if st.button("🔍 ANALYZE EMAIL"):

    if email_input.strip() == "":
        st.warning("Please enter an email message!")

    else:
        email_vector = vectorizer.transform(
            [email_input]
        )

        prediction = model.predict(email_vector)[0]

        probabilities = model.predict_proba(
            email_vector
        )[0]

        confidence = max(probabilities) * 100

        st.divider()
        st.subheader("📊 Prediction Result")

        if prediction == "Spam":

            st.error("🚨 SPAM EMAIL DETECTED!")

            st.write(
                "Warning! This email may be unwanted or suspicious."
            )

        else:

            st.success("✅ NOT SPAM")

            st.write(
                "This email appears to be legitimate."
            )

        st.progress(float(max(probabilities)))

        st.write(
            f"Model prediction confidence: {confidence:.2f}%"
        )

        st.caption(
            "Confidence is the model's estimated probability, "
            "not a guarantee that the prediction is correct."
        )

# -------------------------------
# 8. FOOTER
# -------------------------------

st.divider()

st.markdown(
    "<center>Developed using Python, Streamlit and Naive Bayes</center>",
    unsafe_allow_html=True
)

st.markdown(
    "<center>Spam Email Detection Project | BCA</center>",
    unsafe_allow_html=True
)
