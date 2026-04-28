import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, precision_score, recall_score, f1_score, accuracy_score, roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay, auc
from tqdm import tqdm
from textblob import TextBlob
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import re
import matplotlib.pyplot as plt

# Load the dataset
file_path = "MultiClass_CyberBully_Dataset.xlsx"
df = pd.read_excel(file_path)

# Check the dataframe structure
print(df.head())

# Feature extraction functions
def extract_features(df):
    df['text_length'] = df['tweet_text'].apply(len)
    df['num_hashtags'] = df['tweet_text'].apply(lambda x: len(re.findall(r'#\w+', x)))
    df['num_mentions'] = df['tweet_text'].apply(lambda x: len(re.findall(r'@\w+', x)))
    df['num_urls'] = df['tweet_text'].apply(lambda x: len(re.findall(r'http[s]?://\S+', x)))
    df['sentiment'] = df['tweet_text'].apply(lambda x: TextBlob(x).sentiment.polarity)
    return df

df = extract_features(df)

# Preprocess the data
X_text = df['tweet_text']
y = df['label']

# Split the data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X_text, y, test_size=0.2, random_state=42, stratify=y)

# Define the pipeline
pipeline = ImbPipeline([
    ('tfidf', TfidfVectorizer(stop_words='english')),
    ('smote', SMOTE()),
    ('nb', MultinomialNB())
])

# Define the parameter grid
param_grid = {
    'tfidf__max_features': [5000, 10000, 20000],
    'tfidf__ngram_range': [(1, 1), (1, 2), (1, 3)],
    'nb__alpha': [0.01, 0.1, 1]
}

# Perform grid search with cross-validation
grid_search = GridSearchCV(pipeline, param_grid, cv=5, n_jobs=-1, scoring='accuracy')

# Train the model with a progress bar
for epoch in tqdm(range(1)):
    grid_search.fit(X_train, y_train)

# Best parameters and estimator
best_params = grid_search.best_params_
best_estimator = grid_search.best_estimator_

# Print best parameters
print(f"Best Parameters with SMOTE: {best_params}")

# Make predictions
y_pred = best_estimator.predict(X_test)

# Print classification report
print("Classification Report with SMOTE:")
print(classification_report(y_test, y_pred))

# Calculate and print precision, recall, F1-score, and accuracy
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')
accuracy = accuracy_score(y_test, y_pred)

# Calculate AUC-ROC score
y_pred_proba = best_estimator.predict_proba(X_test)
roc_auc = roc_auc_score(y_test, y_pred_proba, multi_class='ovr', average='weighted')

print(f"Accuracy: {accuracy*100:.2f}%")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")
print(f"AUC-ROC Score: {roc_auc:.4f}")

# Plotting confusion matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap=plt.cm.Blues)
plt.title('Confusion Matrix')
plt.show()

# Plotting AUC-ROC curve
fpr = {}
tpr = {}
roc_auc = {}
for i in range(len(df['label'].unique())):
    fpr[i], tpr[i], _ = roc_curve(y_test == i, y_pred_proba[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

plt.figure(figsize=(10, 8))
for i in range(len(df['label'].unique())):
    plt.plot(fpr[i], tpr[i], label=f'Class {i} (area = {roc_auc[i]:0.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('AUC-ROC Curve for Naive Bayes')
plt.legend(loc="lower right")
plt.show()
