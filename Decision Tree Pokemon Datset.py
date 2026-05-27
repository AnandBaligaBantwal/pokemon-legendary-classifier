import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import recall_score
from sklearn.metrics import (
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)

pokemon = pd.read_csv("Pokemon.csv")

pokemon
pokemon.dtypes
pokemon.isnull().sum()

pokemon.duplicated().sum()

pokemon.shape

pokemon["Legendary"].nunique()

pokemon["Legendary"] = pokemon["Legendary"].map({True: 0, False: 1})

pokemon.head()

pokemon.drop(columns="#", inplace=True)

categorical_cols = pokemon.select_dtypes(include=["object"]).columns

le = LabelEncoder()
for col in categorical_cols:
    pokemon[col] = le.fit_transform(pokemon[col].astype(str))

X = pokemon.drop("Legendary", axis=1)
y = pokemon["Legendary"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)

dec_tree = DecisionTreeClassifier()
dec_tree.fit(X_train, y_train)

y_pred = dec_tree.predict(X_test)
accuracy_score(y_test, y_pred)

y_pred_train = dec_tree.predict(X_train)
accuracy_score(y_train, y_pred_train)

pokemon[pokemon["Defense"] == pokemon["Defense"].max()].shape[0]


sensitivity = recall_score(y_test, y_pred, pos_label=0)

print(f"Sensitivity for False class: {sensitivity:.2f}")


print(
    classification_report(
        y_test, y_pred, target_names=["False (Non-Legendary)", "True (Legendary)"]
    )
)

sensitivity_true = recall_score(y_test, y_pred, pos_label=1)
sensitivity_false = recall_score(y_test, y_pred, pos_label=0)

sensitivity_true, sensitivity_false

true_pred_count = np.sum(y_pred == 1)
false_pred_count = np.sum(y_pred == 0)

true_pred_count, false_pred_count

misclassified_alt = np.sum(y_test != y_pred)
misclassified_alt
