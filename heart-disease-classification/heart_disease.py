import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

#import the 5 classification methods
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier


url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
           'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']

df = pd.read_csv(url, names=columns, na_values='?')

df = df.dropna() 

df['target'] = df['target'].apply(lambda x: 1 if x > 0 else 0)


X = df.drop('target', axis=1)
y = df['target']


plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title('Feature Correlation Heatmap', fontsize=16)
plt.tight_layout()
plt.show()


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


classifiers = {
    "Logistic Regression": LogisticRegression(),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Support Vector Machine": SVC(),
    "K-Nearest Neighbors": KNeighborsClassifier()
}

results = {}

print("\nCLASSIFIER PERFORMANCE")
for name, clf in classifiers.items():
    
    clf.fit(X_train_scaled, y_train)
    
    y_pred = clf.predict(X_test_scaled)
    
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"{name} Accuracy: {acc:.4f}")


plt.figure(figsize=(10, 6))
sns.barplot(x=list(results.values()), y=list(results.keys()), hue=list(results.keys()), palette="viridis", legend=False)
plt.title('Classifier Accuracy Comparison (UCI Heart Disease)', fontsize=14)
plt.xlabel('Accuracy Score', fontsize=12)
plt.ylabel('Classification Models', fontsize=12)
plt.xlim(0, 1.0)
plt.tight_layout()
plt.show()


rf_model = classifiers["Random Forest"]
importances = rf_model.feature_importances_

feature_importance_df = pd.DataFrame({
    'Attribute': X.columns,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

print("\nMOST IMPORTANT ATTRIBUTES")
print(feature_importance_df.head())

plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Attribute', hue='Attribute', data=feature_importance_df, palette="mako", legend=False)
plt.title('Feature Importances for Predicting Heart Disease (Random Forest)', fontsize=14)
plt.xlabel('Relative Importance', fontsize=12)
plt.ylabel('Clinical Attribute', fontsize=12)
plt.tight_layout()
plt.show()
