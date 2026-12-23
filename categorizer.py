import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

# 1. Load data
df = pd.read_csv("transactions.csv")
X = df["description"]
y = df["category"]

# 2. Split: 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 3. Pipeline: text -> TF-IDF numbers -> Logistic Regression
model = make_pipeline(
    TfidfVectorizer(lowercase=True, ngram_range=(1, 2)),
    LogisticRegression(max_iter=1000)
)
model.fit(X_train, y_train)

# 4. Evaluate on unseen data
pred = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, pred) * 100, 2), "%")
print("\n", classification_report(y_test, pred))

# 5. Confusion matrix
cm = confusion_matrix(y_test, pred, labels=model.classes_)
ConfusionMatrixDisplay(cm, display_labels=model.classes_).plot(xticks_rotation=45)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()

# 6. Try new descriptions
tests = ["Swiggy dinner", "Uber to college", "Amazon shoes", "Netflix", "Jio plan"]
for t, p in zip(tests, model.predict(tests)):
    print(f"{t!r} -> {p}")

# 7. Save model for the dashboard (Day 4)
joblib.dump(model, "categorizer.joblib")
print("\nModel saved as categorizer.joblib")