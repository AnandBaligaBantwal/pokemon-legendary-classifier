## 📊 Project Overview
A Machine Learning pipeline using a `DecisionTreeClassifier` to predict whether a Pokémon holds "Legendary" status based on its base combat statistics and generation attributes.

## 🛠️ Key Work Done
* **Data Cleaning:** Removed database primary keys (like `#`) to eliminate data leakage and ensure splits were calculated purely on real gameplay attributes.
* **Feature Engineering:** Implemented a global `LabelEncoder` process to map categorical string features (`Type 1`, `Type 2`) into numerical formats acceptable by the tree.
* **Class Imbalance Evaluation:** Because Legendary Pokémon are extremely rare in the dataset, the pipeline bypasses basic accuracy to track specific minority class performance via standalone precision and recall matrices.

## 🎯 Significance
* **Handles Highly Imbalanced Data:** Showcases a clean framework for diagnosing and evaluating sparse target events where standard accuracy metrics fail.
* **Gamification Insights:** Decodes the underlying statistical thresholds game designers use to gate character rarity and competitive power scaling.
