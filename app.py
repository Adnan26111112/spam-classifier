import streamlit as st
import pickle
import string
import nltk


from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Download required nltk packages
import nltk

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
# Page settings
st.set_page_config(
    page_title="SMS Spam Classifier",
    layout="centered"
)

# Load saved model and vectorizer
tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
model = pickle.load(open('model.pkl', 'rb'))

# Stemmer
ps = PorterStemmer()


# Text preprocessing function
def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []

    # Remove special characters
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    # Remove stopwords and punctuation
    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    # Stemming
    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)


# Title
st.title("📩 Email / SMS Spam Classifier")

st.write(
    "Enter a message below to check whether it is **Spam** or **Not Spam**."
)

# Input field
input_sms = st.text_area(
    "Enter your message",
    height=150,
    placeholder="Type your message here..."
)

# Predict button
if st.button("Predict"):

    if input_sms.strip() == "":
        st.warning("Please enter a message.")
    else:

        # Preprocess text
        transformed_sms = transform_text(input_sms)

        # Vectorize
        vector_input = tfidf.transform([transformed_sms])

        # Predict
        result = model.predict(vector_input)[0]

        st.divider()

        # Display result
        if result == 1:
            st.error("🚨 This message is SPAM")
        else:
            st.success("✅ This message is NOT SPAM")

# Footer
st.markdown("---")
st.caption("Built using NLP, TF-IDF and Machine Learning")
