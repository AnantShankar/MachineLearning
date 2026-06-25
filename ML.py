import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    accuracy_score,
    f1_score
)

# Set plotting style for professional report visualisations
sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.size': 11, 'axes.labelsize': 12, 'figure.titlesize': 14})

# ==========================================
# 1. DATA PREPARATION & EDA (Brief Sec 1)
# ==========================================

# Replace this with your actual assigned dataset file path
# df = pd.read_csv("your_assigned_dataset.csv")

# Simulated Dataset for Pipeline Demonstration
from sklearn.datasets import make_classification
X_raw, y_raw = make_classification(n_samples=1000, n_features=10, n_informative=7,
                                   n_redundant=3, weights=[0.8, 0.2], random_state=42)
feature_names = [f"Feature_{i}" for i in range(10)]
df = pd.DataFrame(X_raw, columns=feature_names)
df['Target'] = y_raw

print("--- Dataset Summary Statistics ---")
print(df.describe().T[['mean', 'std', '50%']]) # Supports your Section 1.3 requirements

# 1.4 Feature Relationships: Correlation Matrix Heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", cbar=True)
plt.title("Feature Correlation Matrix")
plt.tight_layout()
plt.savefig("correlation_matrix.png", dpi=300)
plt.show()

# ==========================================
# 2. DIMENSIONALITY REDUCTION & PREPROCESSING (Brief Sec 1.5)
# ==========================================

X = df.drop(columns=['Target'])
y = df['Target']

# Stratified split to address potential class imbalances
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Feature Scaling (Crucial for Logistic Regression / PCA)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Optional PCA implementation
pca = PCA(n_components=0.95) # Retain 95% of variance
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

# Plot Explained Variance Ratio to support Section 1.5 text
plt.figure(figsize=(6, 4))
plt.plot(np.cumsum(pca.explained_variance_ratio_), marker='o', linestyle='--')
plt.xlabel('Number of Principal Components')
plt.ylabel('Cumulative Explained Variance')
plt.title('PCA Explained Variance')
plt.tight_layout()
plt.savefig("pca_variance.png", dpi=300)
plt.show()

# NOTE: For the rest of this pipeline, we will use standard scaled data.
# Deciding whether to use PCA or raw features should be critically discussed in your report.

# ==========================================
# 3. MODEL DEVELOPMENT & TRAINING (Brief Sec 2)
# ==========================================

# Model A: Logistic Regression
model_a = LogisticRegression(max_iter=1000, random_state=42)
model_a.fit(X_train_scaled, y_train)

# Model B: Random Forest Classifier
model_b = RandomForestClassifier(n_estimators=100, random_state=42)
model_b.fit(X_train_scaled, y_train)

# ==========================================
# 4. EVALUATION & VISUALIZATION (Brief Sec 4)
# ==========================================

models = {'Logistic Regression (Model A)': model_a, 'Random Forest (Model B)': model_b}
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes = axes.ravel()

plt.figure(figsize=(8, 6)) # For ROC Curve

for idx, (name, model) in enumerate(models.items()):
    # Predictions
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    print(f"\n================ {name} Performance ================")
    print(classification_report(y_test, y_pred))

    # Confusion Matrix Visualisation
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx], cbar=False)
    axes[idx].set_title(f'{name} Confusion Matrix')
    axes[idx].set_xlabel('Predicted Label')
    axes[idx].set_ylabel('True Label')

    # Compute ROC curve metrics
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.2f})')

# Finalise Confusion Matrix Subplots
fig.tight_layout()
fig.savefig("confusion_matrices.png", dpi=300)

# Finalise and save ROC Plot
plt.plot([0, 1], [0, 1], color='navy', linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("roc_curves.png", dpi=300)
plt.show()

# ==========================================
# 5. FEATURE INFLUENCE / INTERPRETABILITY (Brief Sec 2.1 & 5.3)
# ==========================================

# Plot Feature Importance for Random Forest
importances = model_b.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(10, 5))
plt.title("Random Forest Feature Importances")
plt.bar(range(X_train.shape[1]), importances[indices], align="center")
plt.xticks(range(X_train.shape[1]), [feature_names[i] for i in indices], rotation=45)
plt.xlim([-1, X_train.shape[1]])
plt.tight_layout()
plt.savefig("feature_importances.png", dpi=300)
plt.show()