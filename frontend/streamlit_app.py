import os

import requests
import streamlit as st

st.set_page_config(page_title="SMS Spam Checker", page_icon="✉️", layout="centered")


def get_api_url() -> str:
    """Deployed: read from Streamlit secrets. Local: fall back to the local API."""
    try:
        return st.secrets["API_URL"].rstrip("/")
    except Exception:
        return os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")


API_URL = get_api_url()

EXAMPLES = {
    "Prize scam": "WINNER!! You have won a £1000 prize. Call 09061701461 now to claim.",
    "Free entry offer": "Free entry! Text WIN to 80086 now to receive your reward. T&Cs apply.",
    "Normal message": "Hey, are we still meeting for lunch tomorrow? Let me know what time works.",
}

# ---------- Styling ----------
st.markdown(
    """
    <style>
    .block-container { max-width: 720px; padding-top: 2.5rem; }
    .result-card { border-radius: 12px; padding: 1.25rem 1.5rem; margin-top: 1rem; border: 1px solid; }
    .result-spam { background: rgba(220, 53, 69, 0.10); border-color: rgba(220, 53, 69, 0.45); }
    .result-ham  { background: rgba(25, 135, 84, 0.10);  border-color: rgba(25, 135, 84, 0.45); }
    .result-title { font-size: 1.4rem; font-weight: 600; margin: 0 0 0.25rem 0; }
    .result-text { margin: 0; opacity: 0.85; }
    .meter { height: 10px; border-radius: 6px; background: rgba(128,128,128,0.25);
             margin: 1rem 0 0.35rem 0; position: relative; overflow: visible; }
    .meter-fill { height: 100%; border-radius: 6px; }
    .meter-mark { position: absolute; top: -4px; width: 2px; height: 18px; background: currentColor; opacity: 0.6; }
    .meter-labels { display: flex; justify-content: space-between; font-size: 0.8rem; opacity: 0.65; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Header ----------
st.title("SMS Spam Checker")
st.write("Paste a text message and see whether it looks like spam.")

# ---------- Input ----------
if "message_text" not in st.session_state:
    st.session_state.message_text = ""


def load_example(text: str) -> None:
    st.session_state.message_text = text


st.text_area(
    "Message",
    key="message_text",
    height=140,
    max_chars=1000,
    placeholder="Type or paste a message here...",
)

st.caption("Or try an example:")
columns = st.columns(len(EXAMPLES))
for column, (name, text) in zip(columns, EXAMPLES.items()):
    column.button(name, on_click=load_example, args=(text,), use_container_width=True)

check_clicked = st.button("Check message", type="primary", use_container_width=True)


# ---------- Call the API ----------
def check_message(text: str) -> dict:
    """Ask the API to score the message. Retries once, since a sleeping API can be slow to wake."""
    last_error = None
    for _ in range(2):
        try:
            response = requests.post(f"{API_URL}/predict", json={"text": text}, timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as error:
            last_error = error
    raise last_error


# ---------- Result ----------
if check_clicked:
    message = st.session_state.message_text.strip()

    if not message:
        st.warning("Enter a message first.")
    else:
        try:
            with st.spinner("Checking..."):
                result = check_message(message)
        except requests.RequestException:
            st.error(
                "Couldn't reach the prediction service. If it has been idle it may need a "
                "moment to wake up, so try again in a few seconds."
            )
        else:
            probability = result["spam_probability"]
            threshold = result["threshold"]
            is_spam = result["label"] == "spam"

            if is_spam:
                title = "Likely spam"
                text = "This message looks like the spam the model was trained on."
                css, colour = "result-spam", "#dc3545"
            else:
                title = "Looks fine"
                text = "This message doesn't look like spam."
                css, colour = "result-ham", "#198754"

            st.markdown(
                f"""
                <div class="result-card {css}">
                    <p class="result-title">{title}</p>
                    <p class="result-text">{text}</p>
                    <div class="meter">
                        <div class="meter-fill" style="width:{probability * 100:.1f}%; background:{colour};"></div>
                        <div class="meter-mark" style="left:{threshold * 100:.1f}%;"></div>
                    </div>
                    <div class="meter-labels">
                        <span>0%</span>
                        <span>Spam score: {probability:.0%}</span>
                        <span>100%</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(
                f"The vertical line marks the cut-off ({threshold:.0%}). Messages scoring above it "
                "are flagged as spam."
            )

# ---------- About ----------
st.divider()
with st.expander("How it works and what it can't do"):
    st.markdown(
        """
        The message is converted into word-frequency features (TF-IDF) and scored by a
        Support Vector Machine trained on about 5,000 labelled text messages.

        The cut-off is set high on purpose: wrongly blocking a real message is treated as worse
        than letting an occasional spam message through. On held-out test data the model
        flagged 111 of 131 spam messages and wrongly flagged 1 of 903 real ones.

        **Limits to keep in mind:**
        - The training data is small and older, and mostly from UK messages, so newer scams or
          messages from other regions can slip through.
        - Short, code-like spam (for example just a keyword and a number) is easy to miss.
        - The score is a guide, not a verdict.
        """
    )