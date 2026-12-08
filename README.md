# SMS Spam Detection

A text classifier that decides whether an SMS message is spam, served through an API and a simple web app where anyone can paste a message and see how it scores.

Built as my capstone project for the **Tech4Youth Advanced ICT Skills Training Programme** (ML/AI Engineering Track) at the Roar Hub, University of Nigeria, Nsukka.

**Live app:** https://sms-spam-scanner.streamlit.app | **API:** https://sms-spam-api.vercel.app | **Interactive API docs:** https://sms-spam-api.vercel.app/docs

---

## Summary

| | |
|---|---|
| **Task** | Binary text classification (ham vs spam) |
| **Data** | SMS Spam Collection, 5,169 unique messages after cleaning |
| **Model** | TF-IDF features and a Linear SVM, tuned with cross-validation |
| **Test result** | Precision 0.99, recall 0.85, F1 0.91, ROC-AUC 0.994 |
| **Stack** | Python, scikit-learn, FastAPI, Streamlit |
| **Deployment** | API on Vercel, app on Streamlit Community Cloud |

On 1,034 held-out test messages, the model caught 111 of 131 spam messages and wrongly flagged 1 of 903 legitimate messages. ("Ham" means a normal, non-spam message.)

## Why I built this

Spam texts waste time, and many of them are scams. A filter has to handle two kinds of mistake that do not cost the same: missing a spam message is annoying, but blocking a legitimate message (a bank alert, a code from a friend) can be costly. I wanted to build something that handles that trade-off on purpose, and to be clear about how well it works and where it fails.

## The data

**SMS Spam Collection** (UCI Machine Learning Repository, also on Kaggle): 5,572 labelled messages, each marked `ham` (a normal message) or `spam`.

- 403 exact duplicates (309 ham, 94 spam) were removed, leaving **5,169 messages**: 4,516 ham and 653 spam (**12.6% spam**).
- No message appeared with two different labels.
- The text contains encoding artefacts (for example `å£` for the pound sign) and HTML codes (`&lt;#&gt;`). I left them as they are, since they appear consistently.

Source: https://archive.ics.uci.edu/dataset/228/sms+spam+collection (also on Kaggle as `spam.csv`).

The data is not committed to this repo. To reproduce my work, download the file and put it at `data/raw/spam.csv`.

## What I found in the data

- **Imbalance:** a model that always answered "ham" would be 87% accurate and catch nothing, so I judged models on precision, recall and F1 for the spam class instead of accuracy.
- **Length:** the median spam message is 149 characters against 52 for ham. Spam is also very uniform, with most messages between 132 and 157 characters.
- **Digits:** spam averages about 15 digits per message against 0.3 for ham (phone numbers, prices, short codes).
- **Style:** 33% of spam mentions a currency symbol (0.4% of ham), 14% contains a link (almost no ham), and spam uses more exclamation marks and capital letters.

## Approach

1. **Exploration:** class balance, duplicates, length and style features, and common words in each class.
2. **Split:** 80/20, stratified, giving 4,135 training and 1,034 test messages, with the same spam share (about 12.6%) in each.
3. **Baseline:** a model that always predicts ham, to show what accuracy alone hides.
4. **Model comparison:** Naive Bayes, Logistic Regression and Linear SVM, each in a scikit-learn Pipeline with TF-IDF, compared with 5-fold cross-validation on the training data only.
5. **Tuning:** a small grid search on the best model, with TF-IDF settings included.
6. **Threshold:** chosen from out-of-fold predictions on the training data, requiring precision of at least 98%.
7. **Final test:** the test set was used once, at the end.
8. **Error analysis:** I read every false positive and false negative.

### Model comparison (5-fold cross-validation, spam class)

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Linear SVM | 0.944 | 0.901 | 0.921 | 0.989 |
| Logistic Regression | 0.911 | 0.918 | 0.914 | 0.988 |
| Naive Bayes | 1.000 | 0.753 | 0.859 | 0.984 |

Naive Bayes never flagged a legitimate message but missed a quarter of the spam. The SVM was best on F1, and tuning (C=3, single words, no minimum word count) raised its cross-validated F1 to 0.927. Two-word phrases did not help on this data.

## Results

Final scores on the held-out test set (1,034 messages, 131 spam):

| Threshold | Precision | Recall | F1 | Legitimate messages wrongly flagged (false positives) | Spam missed (false negatives) |
|---|---|---|---|---|---|
| **0.824 (used)** | 0.99 | 0.85 | 0.91 | 1 of 903 | 20 of 131 |
| 0.5 (default) | 0.94 | 0.89 | 0.91 | about 7 (estimated) | about 14 (estimated) |

ROC-AUC is 0.994 and average precision is 0.98. The test scores matched the cross-validation scores, so there is no sign of overfitting.

All of these numbers come from the held-out test set taken from the dataset. They are not from live messages sent through the app.

**Why a higher threshold?** F1 is the same at both thresholds, so the choice is about which mistake I prefer. Raising the threshold flags fewer legitimate messages, at the cost of missing a few more spam messages. Because wrongly flagging a legitimate message is the worse error, I kept the higher one. A message is flagged as spam only when its score reaches 0.824.

### Where the model fails

- **The one false positive** was "K k:) sms chat with me.", scored 0.995. Words like "sms" and "chat" are common in spam in this dataset.
- **Of the 20 missed spam messages,** 5 were near misses (scores between 0.5 and 0.824). The rest were mostly chat-line and adult ads, whose phone numbers the model cannot generalise from, very short code-like messages (for example just a keyword and a number), and promotions or quizzes that read like normal text.
- **Digits are weakly captured.** The exploration showed digit count separates spam strongly, but word features treat each phone number as a separate rare token.

### What the model relies on

Spam is signalled by words like *txt, mobile, reply, claim, free, prize, won*, price tokens such as "50" and "150p", and web fragments like "www" and "com". Ham is signalled by casual words like *ok, hey, lol, home, come*. The tokens `lt` and `gt` come from HTML codes left in the data and point towards ham.

## How it works

```
 User ──► Streamlit app ──► FastAPI (Vercel) ──► scikit-learn pipeline
          (frontend/)        POST /predict        TF-IDF → SVM → score
                                                  threshold read from the saved file
```

The saved model is a single scikit-learn Pipeline made only of standard components, so the API loads it without any custom code. The decision threshold is saved in the same file, so the API cannot use a different one from the notebook. The model file is about 217 KB.

## Project structure

```
sms-spam-detection/
├── data/
│   └── raw/                  # spam.csv goes here (not committed)
├── notebooks/
│   ├── sms_eda.ipynb         # exploration
│   └── sms_modeling.ipynb    # modelling, evaluation, saving the model
├── backend/                  # deployed on Vercel
│   ├── api/index.py          # FastAPI app
│   ├── models/               # spam_model.joblib (pipeline + threshold)
│   └── requirements.txt
├── frontend/                 # deployed on Streamlit Community Cloud
│   ├── streamlit_app.py
│   └── requirements.txt
├── .streamlit/config.toml    # app theme
├── requirements.txt          # full local environment
└── README.md
```

Run the notebooks in order: `sms_eda.ipynb`, then `sms_modeling.ipynb`.

## Run it locally

Requires Python 3.11 or newer.

```bash
git clone https://github.com/Ogbodo-Oluebube/sms-spam-detection.git
cd sms-spam-detection

python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Download the dataset into `data/raw/spam.csv`. To retrain, run `notebooks/sms_modeling.ipynb`, which saves the model to `backend/models/spam_model.joblib`. The trained model is already included, so you can skip this.

Start the API and the app in two terminals (both with the virtual environment active):

```bash
# Terminal 1: API
cd backend
uvicorn api.index:app --reload

# Terminal 2: app (from the project root)
streamlit run frontend/streamlit_app.py
```

The app opens at http://localhost:8501 and the API docs at http://127.0.0.1:8000/docs. Locally the app talks to `http://127.0.0.1:8000` by default.

## API

**`GET /`** health check

```json
{ "status": "ok", "threshold": 0.824 }
```

**`POST /predict`** score one message (1 to 1,000 characters)

```bash
curl -X POST https://sms-spam-api.vercel.app/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "WINNER!! You have won a £1000 prize. Call 09061701461 now to claim"}'
```

```json
{ "label": "spam", "spam_probability": 1.0, "threshold": 0.824 }
```

Empty or oversized messages return a validation error.

## Deployment

- **Backend (Vercel):** the repository is imported with the **Root Directory** set to `backend`. The backend dependencies are kept small on purpose (no pandas, no plotting libraries) to stay within Vercel's size limits.
- **Frontend (Streamlit Community Cloud):** the main file is `frontend/streamlit_app.py`, and the API address is stored under **Secrets**:

```toml
API_URL = "https://sms-spam-api.vercel.app"
```

No other configuration is needed, and the model is part of the repository. Library versions for `numpy`, `scikit-learn` and `joblib` are pinned and must match between training and the backend, because a saved model can fail to load under a different version.

The first request after a quiet period can be slow while the API wakes up, and a free Streamlit app goes to sleep when unused.

## Limitations

- **Small, older, UK-based data.** 5,169 messages from one source and period. Newer scam styles, other languages and messages from other regions (for example Nigerian bank-alert or loan scams) may be missed. I have not measured performance on them.
- **Short code-like spam is easy to miss,** and so is spam written like normal conversation.
- **Near-duplicates remain.** I removed exact duplicates, but similar messages (for example ones sharing the same footer) can appear in both the training and test sets, which may make the scores slightly optimistic.
- **The score is a guide, not a verdict.** A real system should not delete messages automatically on this basis.
- **The test set is small.** It has only 131 spam messages, so each missed message moves recall by about 0.8 points.

## What I would do next

- Add character n-grams or digit-based features to catch phone numbers and premium-number patterns. I did not do this because the idea came from reading test-set errors, so it would need to be judged with cross-validation.
- Collect and label recent local messages and test on them.
- Try the optional LSTM from the project brief as a comparison. I left it out because TensorFlow is too large for this deployment.

## A note on tools

The project brief suggests NLTK. I did not use it, because scikit-learn's `TfidfVectorizer` already handles lowercasing, tokenisation, stop-word removal and n-grams. That keeps the saved pipeline made of standard components and the API small and quick to start, since NLTK needs extra data files downloaded at runtime.

## Acknowledgements

Thanks to my tutor, Okeke Chinedu, and the Tech4Youth programme at the Roar Hub, UNN. The dataset is the SMS Spam Collection by Almeida and Hidalgo, shared through the UCI Machine Learning Repository.

## About me

**Ogbodo Oluebube**, ML/AI trainee, Tech4Youth Advanced ICT Skills Training Programme
GitHub: [Ogbodo-Oluebube](https://github.com/Ogbodo-Oluebube)