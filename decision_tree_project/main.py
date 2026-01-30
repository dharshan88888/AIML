
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree

# Ensure images directory exists
os.makedirs('decision_tree_project/images', exist_ok=True)

def generate_data():
    print("Generating synthetic data...")
    # Classification Data
    X_cls, y_cls = make_classification(n_samples=1000, n_features=5, n_informative=3, n_redundant=1, random_state=42)
    # Regression Data
    X_reg, y_reg = make_regression(n_samples=500, n_features=5, n_informative=3, noise=10, random_state=42)
    
    return (X_cls, y_cls), (X_reg, y_reg)

def train_classification(X, y):
    print("\n--- Training Classification Trees ---")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 1. Entropy
    clf_entropy = DecisionTreeClassifier(criterion='entropy', random_state=42)
    clf_entropy.fit(X_train, y_train)
    acc_entropy = clf_entropy.score(X_test, y_test)
    print(f"Entropy Model Accuracy: {acc_entropy:.4f}")
    
    # 2. Gini
    clf_gini = DecisionTreeClassifier(criterion='gini', random_state=42)
    clf_gini.fit(X_train, y_train)
    acc_gini = clf_gini.score(X_test, y_test)
    print(f"Gini Model Accuracy: {acc_gini:.4f}")
    
    return clf_entropy, clf_gini, X_train, y_train

def train_regression(X, y):
    print("\n--- Training Regression Tree ---")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    reg = DecisionTreeRegressor(random_state=42)
    reg.fit(X_train, y_train)
    score = reg.score(X_test, y_test)
    print(f"Regression Model R2 Score: {score:.4f}")
    
    return reg, X_train, y_train

def visualize_tree(model, feature_names, filename, title):
    plt.figure(figsize=(20, 10))
    plot_tree(model, filled=True, feature_names=feature_names, rounded=True)
    plt.title(title)
    plt.savefig(f'decision_tree_project/images/{filename}')
    plt.close()
    print(f"Saved visualization to decision_tree_project/images/{filename}")

def plot_feature_importance(model, feature_names, filename, title):
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(10, 6))
    plt.title(title)
    plt.bar(range(len(importances)), importances[indices], align='center')
    plt.xticks(range(len(importances)), [feature_names[i] for i in indices])
    plt.xlabel('Feature')
    plt.ylabel('Importance')
    plt.savefig(f'decision_tree_project/images/{filename}')
    plt.close()
    print(f"Saved importance plot to decision_tree_project/images/{filename}")

if __name__ == "__main__":
    (X_cls, y_cls), (X_reg, y_reg) = generate_data()
    
    # Classification
    clf_entropy, clf_gini, X_train_cls, y_train_cls = train_classification(X_cls, y_cls)
    
    feature_names_cls = [f'Feat_{i}' for i in range(X_cls.shape[1])]
    visualize_tree(clf_entropy, feature_names_cls, 'classification_tree_entropy.png', "Classification Tree (Entropy)")
    plot_feature_importance(clf_entropy, feature_names_cls, 'feature_importance_entropy.png', "Feature Importance (Entropy)")
    
    # Regression
    reg_model, X_train_reg, y_train_reg = train_regression(X_reg, y_reg)
    feature_names_reg = [f'Feat_{i}' for i in range(X_reg.shape[1])]
    visualize_tree(reg_model, feature_names_reg, 'regression_tree.png', "Regression Tree")

    # --- Pruning ---
    print("\n--- Model Optimization (Pruning) ---")
    
    # 1. Pre-pruning
    print("\nPre-pruning: Training with max_depth=3")
    clf_pre_pruned = DecisionTreeClassifier(criterion='entropy', max_depth=3, random_state=42)
    clf_pre_pruned.fit(X_train_cls, y_train_cls)
    print(f"Pre-pruned Model Accuracy: {clf_pre_pruned.score(X_cls, y_cls):.4f}")
    visualize_tree(clf_pre_pruned, feature_names_cls, 'pre_pruned_tree.png', "Pre-Pruned Tree (max_depth=3)")
    
    # 2. Post-pruning (Cost Complexity)
    print("\nPost-pruning: Cost Complexity Pruning")
    path = clf_entropy.cost_complexity_pruning_path(X_train_cls, y_train_cls)
    ccp_alphas, impurities = path.ccp_alphas, path.impurities
    
    # Train models with different alphas
    clfs = []
    for ccp_alpha in ccp_alphas:
        clf = DecisionTreeClassifier(random_state=42, ccp_alpha=ccp_alpha)
        clf.fit(X_train_cls, y_train_cls)
        clfs.append(clf)
    
    # Find best alpha (simple logic: best test score)
    # Note: In a real scenario, we'd use cross-validation or a validation set. 
    # Here we use the existing test set for demonstration.
    X_test_cls = X_cls # ideally specific test set
    # Let's split properly inside main for consistency if not returned
    # But wait, X_train_cls was returned from train_classification, but we need X_test to evaluate.
    # I'll create a new split here to be clean or use the one inside. 
    # Better: Re-split here to be sure.
    X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(X_cls, y_cls, test_size=0.2, random_state=42)
    
    train_scores = [clf.score(X_train_p, y_train_p) for clf in clfs]
    test_scores = [clf.score(X_test_p, y_test_p) for clf in clfs]
    
    # Plot alpha vs accuracy
    fig, ax = plt.subplots()
    ax.set_xlabel("alpha")
    ax.set_ylabel("accuracy")
    ax.set_title("Accuracy vs alpha for training and testing sets")
    ax.plot(ccp_alphas, train_scores, marker='o', label="train", drawstyle="steps-post")
    ax.plot(ccp_alphas, test_scores, marker='o', label="test", drawstyle="steps-post")
    ax.legend()
    plt.savefig('decision_tree_project/images/post_pruning_alphas.png')
    plt.close()
    print("Saved alpha plot to decision_tree_project/images/post_pruning_alphas.png")
    
    # Pick the model with best test score
    best_idx = np.argmax(test_scores)
    best_clf = clfs[best_idx]
    print(f"Best alpha: {ccp_alphas[best_idx]:.4f}, Test Score: {test_scores[best_idx]:.4f}")
    visualize_tree(best_clf, feature_names_cls, 'post_pruned_tree_best.png', f"Post-Pruned Tree (alpha={ccp_alphas[best_idx]:.4f})")


