import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib
import seaborn as sns
import matplotlib.pyplot as plt

# 🟢 Load data
print("📂 Loading datasets...")
normal = pd.read_csv("normal_data.csv")
drowsy = pd.read_csv("drowsy_data.csv")

# Combine both datasets
data = pd.concat([normal, drowsy], ignore_index=True)
print(f"✅ Loaded {len(data)} total records")

# 🧩 Prepare features and labels
X = data[['angle', 'delta']]
y = data['state']

# 🧠 Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("📊 Training model...")

# 🌲 Train Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 📈 Evaluate model
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n✅ Model Accuracy: {acc*100:.2f}%")

# 💾 Save model
joblib.dump(model, "steering_model.pkl")
print("💾 Model saved as steering_model.pkl")

# 🔍 Optional: show confusion matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Normal", "Drowsy"], yticklabels=["Normal", "Drowsy"])
plt.title("Confusion Matrix - Steering Behavior Classifier")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
