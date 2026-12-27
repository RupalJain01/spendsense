# 🕵️ SpendSense: Intelligent Expense Detective

SpendSense categorizes expenses with NLP and detects unusual spending with machine learning, then explains **why** each transaction looks suspicious in plain language.

**🔗 Live demo:** https://spendsense-rupalj919.streamlit.app/

> Most expense trackers only record what you spend. SpendSense also tells you what looks unusual.

![Anomalies tab](screenshots/anomalies.png)

## Features

- **Auto-categorization:** predicts a category (Food, Transport, Shopping, ...) from a transaction description, with a confidence score and a low-confidence warning.
- **Anomaly detection:** Isolation Forest with category-aware features, plus a z-score baseline. Switch between them in the sidebar.
- **Live metrics:** precision, recall and F1 update as you move the sensitivity slider.
- **Plain-language explanations:** e.g. "₹4,500 on Shopping is 5.2x your average and higher than 99% of your Shopping transactions."
- **Budget tracker:** set monthly limits per category and see over-budget months.
- **Interactive dashboard:** date, category, amount and text filters, 6 tabs, CSV export.
- **Upload your own CSV:** if there is no `category` column, the model fills it in.

## Screenshots

| Overview | Categorizer |
|---|---|
| ![Overview](screenshots/overview.png) | ![Categorizer](screenshots/categorizer.png) |

| Budget |
|---|
| ![Budget](screenshots/budget.png) |

## Tech stack

Python, pandas, NumPy, scikit-learn, Plotly, Streamlit, joblib. Deployed on Streamlit Community Cloud.

## How it works

**1. Categorizer.** Descriptions are converted to numbers with TF-IDF (unigrams and bigrams), then a Logistic Regression model predicts one of 6 categories. Trained on 80% of the data and tested on the held-out 20%.

**2. Anomaly detector.** For each transaction I compute:
- `z_score`: how many standard deviations above the category average
- `ratio`: amount divided by the category average

Isolation Forest is trained on `amount`, `z_score` and `ratio`. These features tell the model what is normal *for that category*: ₹2,000 is ordinary for Shopping but unusual for Food.

**3. Explanations.** Each flagged transaction gets a sentence built from its ratio, its percentile within its category, and the typical amount for that category.

## Results

Measured on synthetic data with 15 planted anomalies (459 transactions):

| Method | Flagged | Caught | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Z-score > 3.0 | 9 | 9/15 | 1.00 | 0.60 | 0.75 |
| Z-score > 2.0 | 13 | 13/15 | 1.00 | 0.87 | 0.93 |
| Isolation Forest (amount only) | 16 | 6/15 | 0.38 | 0.40 | 0.39 |
| **Isolation Forest (amount + z-score + ratio)** | 16 | **15/15** | **0.94** | **1.00** | **0.97** |

Categorizer: 100% accuracy on the held-out test set (see Limitations).

**Key finding:** adding category-aware features raised F1 from 0.39 to 0.97, because the model learns what is unusual for each category.

## Limitations

- **Synthetic data.** Transactions are generated with a small fixed vocabulary (24 descriptions). The 100% categorizer accuracy reflects easy data, not real-world difficulty. Real bank descriptions (e.g. `UPI/SWIGGY*BLR/4821`) are messier.
- **Unknown words.** Words outside the training vocabulary (e.g. "shoes") fall back to a low-confidence guess. The app warns the user.
- **Simple planted anomalies.** Anomalies are normal amounts multiplied by 5-10x, so detection is easier than real fraud or unusual behaviour.
- **Flag rate.** The 3.3% default comes from knowing 15 of 459 rows are anomalies. A real user would not know this, which is why the app has a slider.
- **Features use all data.** Category averages include the anomalies themselves.

## Future work

- Test on real, anonymized bank statements
- Use text embeddings for a larger vocabulary
- Per-user thresholds and seasonal patterns

## Run locally

```bash
git clone https://github.com/RupalJain01/spendsense.git
cd spendsense
python -m venv venv
venv\Scripts\activate        # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
python generate_data.py      # optional: regenerate the synthetic data
python categorizer.py        # optional: retrain the categorizer
streamlit run app.py
```

## Project structure

```
spendsense/
├── app.py              # Streamlit dashboard
├── generate_data.py    # synthetic data with planted anomalies
├── categorizer.py      # trains the TF-IDF + Logistic Regression model
├── anomaly.py          # compares z-score vs Isolation Forest
├── explore.py          # data exploration and charts
├── transactions.csv    # synthetic dataset
├── categorizer.joblib  # saved model
└── requirements.txt
```

## Author

Rupal Jain, 2nd-year BTech (CS-AIML)
GitHub: https://github.com/RupalJain01