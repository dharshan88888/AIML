# Decision Tree Construction Report

## 1. Concept of Decision Trees
A decision tree is a flowchart-like structure in which each internal node represents a "test" on an attribute (e.g. whether a coin flip comes up heads or tails), each branch represents the outcome of the test, and each leaf node represents a class label (decision taken after computing all attributes). The paths from root to leaf represent classification rules.

### Splitting Criteria
Two common criteria for splitting nodes in classification trees are **Entropy** (Information Gain) and **Gini Impurity**.

#### Entropy & Information Gain
Entropy measures the impurity or check of a collection of examples. It is defined as:
$$ E(S) = \sum_{i=1}^{c} -p_i \log_2 p_i $$
where $p_i$ is the proportion of examples in class $i$. Information Gain is the reduction in entropy expected from a split.

#### Gini Impurity
Gini impurity is a measure of how often a randomly chosen element from the set would be incorrectly labeled if it was randomly labeled according to the distribution of labels in the subset.
$$ Gini(S) = 1 - \sum_{i=1}^{c} p_i^2 $$

In this project, we implemented both criteria to compare their performance.

## 2. Model Implementation
We implemented decision trees for both classification and regression using `scikit-learn` on synthetic datasets.

### Classification
- **Entropy Model**: Uses Information Gain to split nodes.
- **Gini Model**: Uses Gini Impurity to split nodes.

The visualized tree for the Entropy model:
![Entropy Tree](images/classification_tree_entropy.png)

### Regression
For regression, the tree predicts a continuous value. The splitting criterion is typically Mean Squared Error (MSE).

![Regression Tree](images/regression_tree.png)

## 3. Feature Importance
Decision trees offer interpretability by showing which feature contributed most to the splits.

![Feature Importance](images/feature_importance_entropy.png)

## 4. Model Optimization (Pruning)
Decision trees are prone to overfitting, where they memorize the training data. Pruning is a technique to reduce the size of the tree and improve predictive accuracy by removing sections of the tree that are non-critical and redundant.

### Pre-pruning
We limit the growth of the tree before it perfectly classifies the training set. Common hyperparameters include:
- `max_depth`: Limits the depth of the tree.
- `min_samples_split`: Minimum samples required to split a node.

Example of a pre-pruned tree (`max_depth=3`):
![Pre-Pruned Tree](images/pre_pruned_tree.png)

### Post-pruning (Cost Complexity Pruning)
We build the full tree and then remove branches that provide little power. We use Cost Complexity Pruning:
$$ R_\alpha(T) = R(T) + \alpha|T| $$
where $R(T)$ is the total impurity of tree $T$, $|T|$ is the number of leaf nodes, and $\alpha$ is the complexity parameter.

We analyzed different alpha values:
![Alpha vs Accuracy](images/post_pruning_alphas.png)

The best pruned tree found:
![Post-Pruned Tree](images/post_pruned_tree_best.png)

## 5. Conclusion
This project successfully demonstrated the construction, visualization, and optimization of decision trees. We observed how pruning can simplify the model, potentially increasing generalization while sacrificing some training accuracy.
