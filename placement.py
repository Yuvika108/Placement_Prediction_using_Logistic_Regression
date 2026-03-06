import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from mlxtend.plotting import plot_decision_regions

def load_data(file_path):
    """
    Load dataset and drop the first column (ID/unnamed)
    """
    df = pd.read_csv(file_path)
    df = df.iloc[:, 1:]  # drop first column
    return df

def visualize_data(df):
    """
    Scatter plot and correlation heatmap
    """
    plt.figure(figsize=(6,5))
    plt.scatter(df['cgpa'], df['iq'], c=df['placement'], cmap='bwr', alpha=0.7)
    plt.xlabel("CGPA")
    plt.ylabel("IQ")
    plt.title("CGPA vs IQ (Placement Classification)")
    plt.show()
    
    plt.figure(figsize=(5,4))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
    plt.title("Correlation Heatmap")
    plt.show()

def prepare_data(df, test_size=0.1, random_state=42):
    """
    Split dataset into train and test sets and scale features
    """
    X = df.iloc[:, 0:2].values  # features: CGPA, IQ
    y = df.iloc[:, -1].values    # target: placement
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    return X_train, X_test, y_train, y_test, scaler

def train_model(X_train, y_train):
    """
    Train Logistic Regression classifier
    """
    clf = LogisticRegression()
    clf.fit(X_train, y_train)
    return clf

def evaluate_model(clf, X_test, y_test):
    """
    Predict and evaluate model performance
    """
    y_pred = clf.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
    return y_pred

def plot_decision(clf, X_train, y_train):
    """
    Plot decision regions for training set
    """
    plt.figure(figsize=(6,5))
    plot_decision_regions(X_train, y_train, clf=clf, legend=2)
    plt.title("Decision Regions (Training Set)")
    plt.xlabel("CGPA (scaled)")
    plt.ylabel("IQ (scaled)")
    plt.show()

def save_model(clf, scaler, model_path='model.pkl', scaler_path='scaler.pkl'):
    """
    Save trained model and scaler using pickle
    """
    pickle.dump(clf, open(model_path, 'wb'))
    pickle.dump(scaler, open(scaler_path, 'wb'))
    print(f"Model saved to {model_path} and scaler saved to {scaler_path}")

# ---------- MAIN SCRIPT ----------
if __name__ == "__main__":

    df = load_data('placement.csv')
    visualize_data(df)
    X_train, X_test, y_train, y_test, scaler = prepare_data(df)
    clf = train_model(X_train, y_train)
    evaluate_model(clf, X_test, y_test)
    plot_decision(clf, X_train, y_train)
    save_model(clf, scaler)