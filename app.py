import streamlit as st
import pickle
import pandas as pd

# -----------------------------
# PAGE CONFIGURATION
# -----------------------------

st.set_page_config(
    page_title="Sentiment Analysis for User Feedback",
    page_icon="💬",
    layout="centered"
)

# -----------------------------
# BACKGROUND COLOR
# -----------------------------

st.markdown("""
<style>

.stApp {
    background-color: #FFD600;
}

/* Text Area Border */
textarea {
    border: 3px solid black !important;
    border-radius: 10px !important;
}

/* Text Area Container */
[data-testid="stTextArea"] textarea {
    border: 3px solid black !important;
    border-radius: 10px !important;
    background-color: white !important;
    color: black !important;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# LOAD MODEL & VECTORIZER
# -----------------------------

model = pickle.load(open("sentiment_model.pkl", "rb"))
tfidf = pickle.load(open("tfidf_vectorizer.pkl", "rb"))

# -----------------------------
# TITLE
# -----------------------------

st.markdown(
    """
    <h1 style='text-align: center; color: black; font-weight: 800;'>
    🤖💬 Sentiment Analysis for User Feedback
    </h1>
    """,
    unsafe_allow_html=True
)

st.markdown("""
<h3 style='text-align:center; color:black;'>
😊 😐 😞
</h3>
""", unsafe_allow_html=True)


# -----------------------------
# DESCRIPTION
# -----------------------------

st.markdown(
    """
    <h4 style='text-align: center; color: gray;'>
    🔍Analyze customer reviews, comments, messages and feedback using Machine Learning <br>
    <br>
    😊Positive &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; 😐Neutral &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; 😞Negative 

    </h4>
    """,
    unsafe_allow_html=True
)

st.markdown("---")

# -----------------------------
# INPUT AREA
# -----------------------------

user_input = st.text_area(
    "✍🏻 Enter Message",
    height=180,
    placeholder="Type your review, feedback or message here..."
)

# -----------------------------
# PREDICT BUTTON
# -----------------------------

if st.button("🔍 Predict Sentiment"):

    if user_input.strip() == "":
        st.warning("Please enter a message.")

    else:

        # Transform Input
        transformed_text = tfidf.transform([user_input])

        # Prediction
        prediction = model.predict(transformed_text)[0]

        # Confidence Scores
        probabilities = model.predict_proba(transformed_text)[0]

        st.markdown("## 🎯Prediction Result")

        if prediction == "Positive":
            st.markdown("""
                <div style="
                background-color:green;
                padding:15px;
                border-radius:10px;
                text-align:center;
                font-size:24px;
                font-weight:bold;
                color:black;">
                😊 Positive Sentiment
                </div>
                """, unsafe_allow_html=True)

        elif prediction == "Negative":
            st.markdown("""
                <div style="
                background-color:red;
                padding:15px;
                border-radius:10px;
                text-align:center;
                font-size:24px;
                font-weight:bold;
                color:black">
                😞 Negative Sentiment
                </div>
                """, unsafe_allow_html=True)

        else:
            st.markdown("""
                <div style="
                background-color:black;
                padding:15px;
                border-radius:10px;
                text-align:center;
                font-size:24px;
                font-weight:bold;
                color:white;">
                😐 Neutral Sentiment
                </div>
                """, unsafe_allow_html=True)

        st.markdown("---")

        # -----------------------------
        # CONFIDENCE SCORES
        # -----------------------------

        st.subheader("📊 Confidence Scores")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            model.classes_[0],
            f"{probabilities[0]*100:.2f}%"
        )

        col2.metric(
            model.classes_[1],
            f"{probabilities[1]*100:.2f}%"
        )

        col3.metric(
            model.classes_[2],
            f"{probabilities[2]*100:.2f}%"
        )

        # -----------------------------
        # BAR CHART
        # -----------------------------

        confidence_df = pd.DataFrame(
            {"Confidence": probabilities},
            index=model.classes_
        )

        st.bar_chart(confidence_df)

        st.markdown("---")

        # -----------------------------
        # PROGRESS BARS
        # -----------------------------

        st.subheader("📈 Confidence Percentage")

        for sentiment, prob in zip(model.classes_, probabilities):

            st.write(
                f"**{sentiment}: {prob*100:.2f}%**"
            )

            st.progress(float(prob))

        st.markdown("---")

# -----------------------------
# FOOTER
# -----------------------------

st.markdown("---")

st.markdown(
    """
    <div style='text-align:center;color:gray'>
    Built using Streamlit • Logistic Regression • TF-IDF
    </div>
    """,
    unsafe_allow_html=True
)