import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. Create a clean sample dataset (so you don't get stuck hunting for CSVs)
np.random.seed(42)
n = 300

attendance = np.clip(np.random.normal(78, 14, n), 35, 100)
study_hours = np.clip(np.random.normal(3.2, 1.5, n), 0.5, 8.0)
internal_marks = np.clip(np.random.normal(70, 16, n), 25, 100)
participation = np.random.randint(1, 6, n)
prev_score = np.clip(0.45 * internal_marks + 0.35 * attendance + np.random.normal(12, 8, n), 20, 100)

final_score = 0.35 * attendance + 0.25 * internal_marks + 4.0 * study_hours + 2.5 * participation + 0.2 * prev_score
labels = np.where(final_score >= 82, "High", np.where(final_score >= 62, "Average", "Low"))

df = pd.DataFrame({
    "attendance": np.round(attendance, 1),
    "study_hours": np.round(study_hours, 1),
    "internal_marks": np.round(internal_marks, 1),
    "participation": participation,
    "prev_score": np.round(prev_score, 1),
    "performance": labels,
})

df.to_csv("student_data.csv", index=False)

# 2. Save 2 simple EDA charts for your report
plt.figure(figsize=(7, 5))
sns.heatmap(df.drop(columns=["performance"]).corr(), annot=True, cmap="Blues", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("eda_heatmap.png")
plt.close()

plt.figure(figsize=(6, 4))
df["performance"].value_counts().plot(kind="bar", color=["#2e7d32", "#f9a825", "#c62828"])
plt.title("Student Performance Distribution")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("eda_distribution.png")
plt.close()

# 3. Train & compare models
X = df.drop(columns=["performance"])
y = df["performance"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=120, random_state=42),
}

best_name = ""
best_acc = -1
best_model = None

print("Model Accuracy Comparison:")
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f" - {name}: {acc:.2%}")
    if acc > best_acc:
        best_acc = acc
        best_name = name
        best_model = model

joblib.dump(best_model, "model.pkl")
print(f"\nSaved best model ({best_name}) to model.pkl")
