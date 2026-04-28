# Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay
import xgboost as xgb
import matplotlib.pyplot as plt
from tqdm import tqdm
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import time

# Download NLTK data
nltk.download('stopwords')
nltk.download('wordnet')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Load the dataset
file_path = "MultiClass_CyberBully_Dataset.xlsx"
df = pd.read_excel(file_path)

# Enhanced preprocessing function
def preprocess_text(text):
    text = text.lower()
    text = ''.join(e for e in text if e.isalnum() or e.isspace())
    text = ' '.join(lemmatizer.lemmatize(word) for word in text.split() if word not in stop_words)
    return text

# Apply enhanced preprocessing with progress bar
df['cleaned_text'] = [preprocess_text(text) for text in tqdm(df['tweet_text'], desc="Preprocessing")]

# Splitting the data
X = df['cleaned_text']
y = df['label'].astype(int)

# Use a smaller subset for hyperparameter tuning
X_small, _, y_small, _ = train_test_split(X, y, test_size=0.95, random_state=42, stratify=y) # Smaller subset (5% of data)

# Feature extraction using TF-IDF
vectorizer = TfidfVectorizer(max_features=10000)
X_small_tfidf = vectorizer.fit_transform(X_small)

# Expanded hyperparameter grid
param_grid = {
    'max_depth': [4, 6],
    'learning_rate': [0.01, 0.05],
    'n_estimators': [100, 200],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0],
}

xgb_model = xgb.XGBClassifier(objective='multi:softmax', num_class=10, eval_metric='mlogloss')

# Time logging
start_time = time.time()

grid_search = GridSearchCV(estimator=xgb_model, param_grid=param_grid, scoring='accuracy', cv=3, verbose=3, n_jobs=-1)

# Fit the model with progress bar
print("Starting Grid Search...")
grid_search.fit(X_small_tfidf, y_small)

# Time logging
end_time = time.time()
print(f"Grid Search completed in {end_time - start_time} seconds")

# Best parameters from Grid Search
print("Best parameters found: ", grid_search.best_params_)

# Split the full dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Transform the full dataset using the fitted vectorizer
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Retrain the model on the full dataset with the best parameters
best_params = grid_search.best_params_
final_model = xgb.XGBClassifier(objective='multi:softprob', num_class=8, eval_metric='mlogloss', **best_params)
final_model.fit(X_train_tfidf, y_train)

# Predicting on the test set
y_pred_proba = final_model.predict_proba(X_test_tfidf)
y_pred_classes = np.argmax(y_pred_proba, axis=1)

# Evaluation
accuracy = accuracy_score(y_test, y_pred_classes)
precision = precision_score(y_test, y_pred_classes, average='weighted')
recall = recall_score(y_test, y_pred_classes, average='weighted')
f1 = f1_score(y_test, y_pred_classes, average='weighted')
roc_auc = roc_auc_score(y_test, y_pred_proba, multi_class='ovr', average='weighted')

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")
print(f"AUC-ROC Score: {roc_auc:.4f}")

print("\nClassification Report:\n", classification_report(y_test, y_pred_classes))

# Compute ROC curve and ROC area for each class
fpr = dict()
tpr = dict()
roc_auc = dict()
for i in range(8):
    fpr[i], tpr[i], _ = roc_curve(y_test == i, y_pred_proba[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# Plot ROC curve for each class
plt.figure()
for i in range(8):
    plt.plot(fpr[i], tpr[i], label=f'Class {i} (area = {roc_auc[i]:0.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('AUC-ROC Curve for XGBoost')
plt.legend(loc="lower right")
plt.show()

# Generate and plot confusion matrix
cm = confusion_matrix(y_test, y_pred_classes)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[i for i in range(8)])
disp.plot(cmap=plt.cm.Blues)
plt.title('Confusion Matrix for XGBoost')
plt.show()
