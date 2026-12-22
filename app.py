
import re
import pickle
import numpy as np
import pandas as pd
import streamlit as st

from tensorflow.keras.models import load_model

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="BankAssist AI",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. LOAD MODEL AND ARTIFACTS
# ==========================================

@st.cache_resource
def load_artifacts():

    model = load_model("intent_model.keras")

    with open("embedding_lookup.pkl", "rb") as f:
        embedding_lookup = pickle.load(f)

    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    with open("label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)

    return model, embedding_lookup, scaler, label_encoder


model, embedding_lookup, scaler, label_encoder = load_artifacts()

VECTOR_SIZE = len(next(iter(embedding_lookup.values())))

# ==========================================
# 3. SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []

if "result" not in st.session_state:
    st.session_state.result = None

if "feedback" not in st.session_state:
    st.session_state.feedback = {}

if "query_input" not in st.session_state:
    st.session_state.query_input = ""


# ==========================================
# 4. FRIENDLY CATEGORY NAMES
# ==========================================

def format_intent(intent):

    # Convert technical labels into readable names.
    # Example: card_arrival -> Card Arrival

    return intent.replace("_", " ").title()


# ==========================================
# 5. TEXT PREPROCESSING
# ==========================================

def preprocess_text(text):

    text = str(text).lower()

    text = re.sub(r"[^a-z0-9\s]", " ", text)

    tokens = text.split()

    return tokens


# ==========================================
# 6. WORD EMBEDDING VECTORIZATION
# ==========================================

def vectorize_tokens(tokens):

    vectors = [
        embedding_lookup[word]
        for word in tokens
        if word in embedding_lookup
    ]

    if not vectors:

        return np.zeros(
            VECTOR_SIZE,
            dtype=np.float32
        )

    return np.mean(vectors, axis=0)


# ==========================================
# 7. EXAMPLE CUSTOMER QUERIES
# ==========================================

examples = {
    "Card delivery problem":
        "I have ordered my new card but it has not arrived yet.",

    "Forgot my PIN":
        "I forgot my card PIN and need help.",

    "Refund problem":
        "I have not received my refund yet.",

    "Cash withdrawal problem":
        "I tried withdrawing cash but did not receive the money.",

    "Money transfer problem":
        "I transferred money but the receiver has not received it.",

    "Card payment problem":
        "My card payment is getting declined."
}


def select_example():

    selected = st.session_state.example

    if selected != "Choose an example":

        st.session_state.query_input = examples[selected]


# ==========================================
# 8. SIDEBAR
# ==========================================


# ==========================================
# 8. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🏦 BankAssist AI")

    st.caption("Intelligent Banking Customer Support")

    st.divider()

    st.subheader("About the Project")

    st.write(
        "An intelligent banking assistant that understands "
        "customer queries and automatically identifies "
        "their banking requirements."
    )

    st.divider()

    st.subheader("✨ What BankAssist AI Does")

    st.markdown("""
    **💬 Smart Query Understanding**

    Understands the purpose of customer messages.

    **⚡ Instant Classification**

    Automatically identifies banking query categories.

    **📊 Prediction Insights**

    Displays predicted categories and confidence scores.

    **🤝 Customer Assistance**

    Provides general guidance based on the identified query.
    """)

    st.divider()

    st.subheader("🤖 AI Capabilities")

    st.markdown("""
    - 77 Banking Intent Categories
    - Intelligent Text Processing
    - Automated Query Classification
    - Real-time Prediction
    """)

    st.divider()

    st.caption(
        "🔒 Privacy reminder: Never share your "
        "account numbers, card details, PINs or passwords."
    )


# ==========================================
# 9. MAIN DASHBOARD
# ==========================================

st.title("🏦 Banking Customer Support Assistant")

st.write(
    "Enter your banking question below. "
    "Our AI model will identify the type of assistance you need."
)

st.divider()

# ==========================================
# 10. CUSTOMER QUERY INPUT
# ==========================================

st.subheader("💬 Submit Your Banking Query")

st.selectbox(
    "Try an example query",
    ["Choose an example"] + list(examples.keys()),
    key="example",
    on_change=select_example
)

user_query = st.text_area(
    "Enter your question",
    key="query_input",
    placeholder="Example: I have not received my new debit card.",
    height=130
)

predict_button = st.button(
    "🔍 Analyze My Query",
    type="primary",
    use_container_width=True
)


# ==========================================
# 11. PREDICTION
# ==========================================

if predict_button:

    if not user_query.strip():

        st.warning("Please enter a banking query.")

    else:

        tokens = preprocess_text(user_query)

        vector = vectorize_tokens(tokens).reshape(1, -1)

        if np.all(vector == 0):

            st.warning(
                "The model could not recognize any words "
                "from its training vocabulary. Please try "
                "a different banking-related query."
            )

            st.session_state.result = None

        else:

            scaled_vector = scaler.transform(vector)

            probabilities = model.predict(
                scaled_vector,
                verbose=0
            )[0]

            top_indices = np.argsort(probabilities)[::-1][:3]

            top_index = int(top_indices[0])

            predicted_intent = label_encoder.inverse_transform(
                [top_index]
            )[0]

            confidence = float(probabilities[top_index]) * 100

            result = {
                "query": user_query,
                "intent": predicted_intent,
                "confidence": confidence,
                "alternatives": [
                    {
                        "intent": label_encoder.inverse_transform(
                            [int(idx)]
                        )[0],
                        "confidence": float(probabilities[idx]) * 100
                    }
                    for idx in top_indices
                ]
            }

            st.session_state.result = result

            st.session_state.history.insert(0, {
                "Customer Query": user_query,
                "Predicted Category": format_intent(predicted_intent),
                "Confidence": f"{confidence:.2f}%"
            })

            st.session_state.history = (
                st.session_state.history[:20]
            )


# ==========================================
# 12. DISPLAY PREDICTION
# ==========================================

if st.session_state.result:

    result = st.session_state.result

    st.divider()

    st.subheader("✅ Query Analysis Result")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Predicted Banking Category",
            format_intent(result["intent"])
        )

    with col2:

        st.metric(
            "Prediction Score",
            f'{result["confidence"]:.2f}%'
        )

    st.progress(
        min(result["confidence"] / 100, 1.0)
    )

    st.info(
        "The prediction score represents the model's "
        "output probability. It is not a guarantee that "
        "the predicted category is correct."
    )

    # ======================================
    # 13. SUGGESTED NEXT STEP
    # ======================================

    st.subheader("💡 Suggested Next Step")

    st.write(
        "Your query has been categorized as: "
        f"**{format_intent(result['intent'])}**."
    )

    st.write(
        "Please check your bank's official mobile application "
        "or contact its customer support for assistance "
        "with this issue. Never share your PIN or password."
    )

    # ======================================
    # 14. ALTERNATIVE PREDICTIONS
    # ======================================

    with st.expander("📊 View Top 3 Predictions"):

        for rank, item in enumerate(
            result["alternatives"], start=1
        ):

            st.write(
                f"**{rank}. {format_intent(item['intent'])}**"
            )

            st.progress(
                min(item["confidence"] / 100, 1.0)
            )

            st.caption(
                f"Model score: {item['confidence']:.2f}%"
            )

    # ======================================
    # 15. CUSTOMER FEEDBACK
    # ======================================

    st.divider()

    st.subheader("Was this prediction helpful?")

    col1, col2 = st.columns(2)

    with col1:

        if st.button(
            "👍 Yes, helpful",
            use_container_width=True
        ):

            st.session_state.feedback["latest"] = "Helpful"

            st.success("Thank you for your feedback!")

    with col2:

        if st.button(
            "👎 Not helpful",
            use_container_width=True
        ):

            st.session_state.feedback["latest"] = "Not helpful"

            st.info("Thank you. We appreciate your feedback.")


# ==========================================
# 16. QUERY HISTORY
# ==========================================

st.divider()

st.subheader("📋 Recent Query History")

if st.session_state.history:

    history_df = pd.DataFrame(
        st.session_state.history
    )

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    if st.button("🗑️ Clear Query History"):

        st.session_state.history = []

        st.session_state.result = None

        st.rerun()

else:

    st.info(
        "Your previous queries will appear here "
        "after you analyze them."
    )


# ==========================================
# 17. FOOTER
# ==========================================

st.divider()

st.caption(
    "BankAssist AI | NLP + Word Embeddings + Deep Learning | "
    "Educational Project"
)
