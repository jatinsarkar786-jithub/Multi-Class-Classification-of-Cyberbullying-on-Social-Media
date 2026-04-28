import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score, roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
import nltk
from sklearn.model_selection import GridSearchCV
import matplotlib.pyplot as plt
import seaborn as sns

nltk.download('stopwords')

# Load the dataset
file_path = "MultiClass_CyberBully_Dataset.xlsx"
df = pd.read_excel(file_path)

# Initialize stop words and stemmer
stop_words = set(stopwords.words('english'))
stemmer = SnowballStemmer("english")

# Preprocess the text data
def preprocess_text(text):
    text = text.lower()  # Convert to lowercase
    text = re.sub(r'\d+', '', text)  # Remove numbers
    text = re.sub(r'[^\w\s]', '', text)  # Remove punctuation
    text = re.sub(r'\s+', ' ', text)  # Remove extra whitespace
    text = ' '.join([stemmer.stem(word) for word in text.split() if word not in stop_words])  # Remove stop words and stem
    return text.strip()

df['tweet_text'] = df['tweet_text'].apply(preprocess_text)

# Extract features and labels
X = df['tweet_text']
y = df['label']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Define the pipeline
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('scaler', StandardScaler(with_mean=False)),  # with_mean=False because sparse matrices don't support mean centering
    ('logreg', LogisticRegression(max_iter=5000, random_state=42, solver='saga'))
])

# Define a smaller parameter grid
param_grid = {
    'tfidf__max_features': [5000, 10000],
    'tfidf__ngram_range': [(1, 1), (1, 2)],
    'tfidf__min_df': [5, 10],
    'tfidf__max_df': [0.75, 0.85],
    'logreg__C': [0.1, 1],  # Reduced Regularization parameter
    'logreg__penalty': ['l2'],  # Use only 'l2' regularization
    'logreg__tol': [1e-4, 1e-3]  # Tolerance for stopping criteria
}

# Use GridSearchCV for more efficient parameter tuning
grid_search = GridSearchCV(pipeline, param_grid, cv=3, n_jobs=-1, verbose=2)

# Fit the model
grid_search.fit(X_train, y_train)

# Evaluate the best model
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)

print("Best Parameters:", grid_search.best_params_)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("Classification Report:")
print(classification_report(y_test, y_pred, digits=4))

# Generate AUC-ROC curve
y_pred_proba = best_model.predict_proba(X_test)
fpr = {}
tpr = {}
roc_auc = {}
for i in range(len(df['label'].unique())):
    fpr[i], tpr[i], _ = roc_curve(y_test == i, y_pred_proba[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# Plot AUC-ROC curve
plt.figure(figsize=(10, 8))
for i in range(len(df['label'].unique())):
    plt.plot(fpr[i], tpr[i], label=f'Class {i} (area = {roc_auc[i]:0.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('AUC-ROC Curve for Logistic Regression')
plt.legend(loc="lower right")
plt.show()

# Generate and plot confusion matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[i for i in range(len(df['label'].unique()))])
disp.plot(cmap=plt.cm.Blues)
plt.title('Confusion Matrix for Logistic Regression')
plt.show()

# Output additional metrics
precision = classification_report(y_test, y_pred, output_dict=True)['weighted avg']['precision']
recall = classification_report(y_test, y_pred, output_dict=True)['weighted avg']['recall']
f1 = classification_report(y_test, y_pred, output_dict=True)['weighted avg']['f1-score']
roc_auc = roc_auc_score(y_test, y_pred_proba, multi_class='ovo')

print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-Score: {f1:.4f}")
print(f"AUC-ROC: {roc_auc:.4f}")

print("Done!")
