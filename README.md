# Decision Tree Classifier

This project was built using the Titanic dataset as a practical exercise to learn and implement **Decision Tree** algorithms, including overfitting prevention through pre-pruning and post-pruning techniques.

## What Was Done
* Loaded the Titanic dataset using Seaborn and inspected missing values across columns.
* Selected five key predictive features (`pclass`, `sex`, `fare`, `embarked`, and `age`) with `survived` as the target variable.
* Handled missing data using `SimpleImputer` (median imputation for `age` and most-frequent imputation for `embarked`).
* Encoded categorical columns (`sex` and `embarked`) into numerical values using `LabelEncoder`.
* Split the preprocessed dataset into training (80%) and testing (20%) sets (`random_state=42`).
* Trained an unpruned baseline `DecisionTreeClassifier`, achieving **77.65%** test accuracy, and visualized the initial tree structure.
* Applied **pre-pruning** by tuning `max_depth` (2 to 10) and `min_samples_split` (5 to 25), improving test accuracy to **79.89%**.
* Applied **post-pruning** via Cost-Complexity Pruning (`ccp_alpha`), evaluating all effective alpha values from the pruning path.
* Trained the optimal pruned model at `ccp_alpha ≈ 0.00154`, achieving the highest accuracy of **83.80%**, and plotted the final decision tree.

## Conclusion
Unpruned decision trees tend to overfit the training data, resulting in lower generalization accuracy (77.65%). While pre-pruning hyperparameters like `max_depth` provided a moderate improvement (79.89%), post-pruning using Cost-Complexity Pruning (`ccp_alpha`) proved most effective, boosting test accuracy to **83.80%** by systematically removing branches that added complexity without improving generalization.
