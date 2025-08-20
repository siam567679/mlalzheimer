import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, precision_recall_curve, average_precision_score, accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.feature_selection import RFE
from sklearn.model_selection import train_test_split, StratifiedKFold
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import VotingClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ✅ Load the dataset
data = pd.read_excel("oasis_cross-sectional-5708aa0a98d82080.xlsx", engine="openpyxl")

# ✅ Rename columns (Fix "M/F" to "Gender")
data.rename(columns={"M/F": "Gender"}, inplace=True)

# ✅ Print dataset info for debugging
print("First few rows of the dataset:\n", data.head())
print("\nDataset info:\n")
print(data.info())

# ✅ Drop unnecessary columns
if "ID" in data.columns:
    data = data.drop(columns=["ID"])  # Drop patient ID if exists

# ✅ Handle missing values
print("\nMissing values before handling:\n", data.isna().sum())

# Fill missing numerical values with column mean
for col in data.select_dtypes(include=[np.number]).columns:
    data[col].fillna(data[col].mean(), inplace=True)

# Fill missing categorical values with mode
for col in data.select_dtypes(include=["object"]).columns:
    data[col].fillna(data[col].mode()[0], inplace=True)

print("\nMissing values after handling:\n", data.isna().sum())

# ✅ Encode categorical variables
label_encoder = LabelEncoder()

# Encode 'Gender' and other categorical columns
data["Gender"] = label_encoder.fit_transform(data["Gender"])
data["Hand"] = label_encoder.fit_transform(data["Hand"])

# ✅ Convert CDR into binary classification: 0 (Healthy), 1 (Alzheimer’s)
data["CDR"] = (data["CDR"] >= 1).astype(int)

# ✅ Ensure dataset isn't empty
if data.empty:
    raise ValueError("Dataset is empty after preprocessing! Check input file.")

# ✅ Separate features (X) and target (y)
X = data.drop(columns=["CDR"])  # Features
y = data["CDR"]  # Target variable (Alzheimer's or not)

# ✅ Normalize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ✅ Split dataset
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

# ✅ Handle class imbalance with SMOTE
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# ✅ Initialize and train SVC for feature selection with class_weight='balanced'
svc = SVC(kernel="linear", probability=True, class_weight="balanced")
svc.fit(X_train_smote, y_train_smote)

# ✅ Apply Recursive Feature Elimination (RFE)
rfe = RFE(svc, n_features_to_select=8)  # Select 8 best features
X_train_rfe = rfe.fit_transform(X_train_smote, y_train_smote)
X_test_rfe = rfe.transform(X_test)

# ✅ Hyperparameter tuning for SVC
param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': [0.1, 1, 10],
    'kernel': ['linear', 'rbf', 'poly']
}
grid_search = GridSearchCV(SVC(probability=True, class_weight='balanced'), param_grid, cv=5, n_jobs=-1, scoring='accuracy')
grid_search.fit(X_train_rfe, y_train_smote)

# ✅ Best model from GridSearchCV
best_svc = grid_search.best_estimator_

# ✅ Initialize KNN with class_weight='balanced'
knn = KNeighborsClassifier(n_neighbors=5, weights='uniform')

# ✅ Create Voting Classifier (SVC + KNN)
voting_clf = VotingClassifier(estimators=[('svc', best_svc), ('knn', knn)], voting='soft')

# ✅ Train the voting classifier
voting_clf.fit(X_train_rfe, y_train_smote)

# ✅ Predictions
y_pred = voting_clf.predict(X_test_rfe)

# ✅ Print accuracy and classification report
print(f"Accuracy: {accuracy_score(y_test, y_pred)}")
print("Classification Report:")
print(classification_report(y_test, y_pred))

# ✅ Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# ✅ Feature Importance
selected_features = X.columns[rfe.support_]
print("\nTop Important Features:")
print(selected_features)

# ✅ ROC Curve
pred_probs = voting_clf.predict_proba(X_test_rfe)
try:
    fpr, tpr, _ = roc_curve(y_test, pred_probs[:, 1])
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
    plt.title('ROC Curve')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend()
    plt.show()
except ValueError:
    print("Error: Could not compute ROC Curve.")

# ✅ Precision-Recall Curve
try:
    precision, recall, _ = precision_recall_curve(y_test, pred_probs[:, 1])
    average_precision = average_precision_score(y_test, pred_probs[:, 1])
    plt.figure(figsize=(7, 5))
    plt.plot(recall, precision, label=f'Precision-Recall curve (AP = {average_precision:.2f})')
    plt.title('Precision-Recall Curve')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.legend()
    plt.show()
except ValueError:
    print("Error: Could not compute Precision-Recall Curve.")

# ✅ Cross-validation to validate the model performance using StratifiedKFold
skf = StratifiedKFold(n_splits=5, random_state=42, shuffle=True)
cross_val_scores = cross_val_score(voting_clf, X_train_rfe, y_train_smote, cv=skf, scoring='accuracy')
print(f"Cross-validation accuracy: {cross_val_scores.mean()}")