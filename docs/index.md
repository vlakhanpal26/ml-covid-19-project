---
layout: default
title: "Prediction of COVID-19 Perception Using Personal Financial Circumstances"
description: "CS 7641 Group 16"
---

# Introduction and Background

## Literature Review
With its outbreak in March 2020 and millions of cases, the COVID-19 pandemic prompted public health measures like social distancing and mask mandates [2]. Research shows that adherence to these policies is shaped by individual perceptions of COVID-19 severity and personal risk [2]. While studies have examined the links between socioeconomic status, disease transmission, and risk behaviors, little research has explored how personal financial circumstances influence perceptions of illnesses like COVID-19 [3]. Preliminary findings suggest financial anxiety heightens psychological distress related to the virus, while financial preparedness may reduce urgency to follow social distancing guidelines [2,3]. Financial constraints may shape beliefs about personal infection risk and virus spread, potentially more than expected factors like political partisanship or local case severity [1,3].

## Dataset Description and Link
To explore this relationship, we analyze data from [Harvard’s A Survey on Health Care Access During the COVID-19 Pandemic](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/XCKM0V) (June 2020). This dataset includes responses on health care access, financial situations, public health policy views, and COVID-19 perceptions.

# Problem Definition

## Problem
While individual perceptions of COVID-19 severity influence adherence to public health measures, little research has explored how personal financial factors—such as income, employment stability, and health insurance status—shape these beliefs [2,3]. Our project will use classification models on the survey data to determine whether financial status is predictive of individual attitudes toward COVID-19.

## Motivation
Understanding this relationship is crucial for refining public health messaging, improving outreach strategies, and optimizing resource allocation. Economic burdens and disparities in healthcare coverage may directly influence compliance with preventive measures, making it essential to tailor interventions accordingly [2]. Insights from this analysis could enhance pandemic preparedness efforts, ensuring financial constraints are considered in response strategies [2].

# Methods

## Data Preprocessing
1. **One-Hot Encoding**
  - What & Why: One-hot encoding is used to convert categorical variables into numerical form. It creates binary columns for each category, removing any ordinality in the data. This is necessary because machine learning algorithms generally require numerical input and cannot handle categorical variables directly without assuming any inherent ranking or order between categories, which could introduce bias. For our data we used one-hot encoding such that say if a survey question provides multiple options for financial status (e.g., “employed”, “unemployed”, “student”), one-hot encoding transforms these options into separate columns, each representing a choice with a binary value (1 for selected, 0 for not selected).
  - How: We used Pandas to apply one-hot encoding, editing the survey data manually where appropriate by assigning columns for possible responses. For example, when encoding birth year data, we grouped respondents into age categories based on their age in 2021 (e.g., “teenager,” “adult,” “senior”) to reduce the number of unique values. This preprocessing ensured the data was transformed into a numerical format compatible with machine learning models.
2. **Multiple Correspondence Analysis (MCA)**
  - What & Why: MCA is a dimensionality reduction technique, similar to PCA, but better suited for categorical data. We used MCA because we had 84 initial features and only 1211 rows of data, and having so many features with relatively few samples could lead to overfitting. Applying MCA enabled us to reduce the number of features while maintaining a significant portion of the original variance, which makes the model more generalizable and avoids overfitting without losing too much information.
  - How: We applied the MCA technique using the mca.MCA function from the MCA Python package. The feature reduction process took the original 84 features and compressed them into 11, preserving 75% of the original variance and aligning with the 10x rule (samples should be at least 10 times the number of features).


## ML Algorithms and Models
1. **Hierarchical Clustering**
  - What & Why: Hierarchical clustering is an unsupervised learning technique that groups data points based on similarity, producing a tree-like structure called a dendrogram. Although our target variable has three predefined labels, this method helps us explore whether the data naturally clusters into three distinct groups, as expected, or whether there are more or fewer groupings. By identifying the potential number of natural clusters that emerge, we can gain insights into how individuals’ financial circumstances correlate with their perception of COVID-19 and better understand the separability or overlap between the groups. This can help inform future decisions for data preprocessing, feature engineering, or model selection/design.
  - How: We used the scipy.cluster.hierarchy package to apply hierarchical clustering and visualize the results with a dendrogram. After clustering, we “cut” the dendrogram into three clusters, given we have three expected perception classes (not worried, somewhat worried, or very worried about COVID-19). This clustering helped us understand the structure of the data and could inform how we distinguish these categories.
2. **SVMs**
  - What & Why: SVM is a powerful classifier that finds the hyperplane that best separates the classes in high-dimensional spaces. We chose SVM because it performs well with high-dimensional data and complex feature spaces. SVM maximizes the margin between classes, which helps with generalization, especially in cases like ours where there might be complex decision boundaries due to diverse perceptions of COVID-19. Additionally, SVM is robust to overfitting, which is important given our limited sample size, and it can be regularized if necessary to improve performance.
-   How: We implemented SVM using the sklearn.svm.SVC function. The model was trained on the data both with and without MCA applied,andthe SVM classifier was then used to predict the perception of COVID-19.
3. **Logistic Regression** (To be implemented)
  - What & Why: Logistic regression is a simple and effective classification algorithm that models the probability of an event occurring using the sigmoid function. We chose logistic regression as a starting point due to its simplicity and training speed, making it a good baseline model for comparison with more complex methods. It is particularly useful for multi-class classification and also provides interpretable coefficients, helping us understand the impact of each feature on the final prediction. 
-   How: We plan to implement logistic regression using sklearn.linear_model.LogisticRegression, applying softmax and cross-entropy loss to handle multi-class classification. Each category will be treated as a separate class, and the model will output probabilities for each class, allowing us to determine the final predicted category based on the highest probability.


# Results and Discussion

## Multiple Correspondence Analysis (MCA)

We first applied the python mca method on the preprocessed dataset, and generated the following scree plot to visualize the amount of variance captured by each MCA component generated, in order to better understand the method’s performance:

![scree_plot_mca](scree_plot.png)
As expected, the first 10-15 components capture the majority of the variance in our dataset. As mentioned above, we then tested out different variance retention values, and settled on retaining 75% of the variance, which corresponds to 11 MCA components as this value provided an adequate balance between preserving variance yet reducing feature dimensionality as much as possible. We then generated the following heat map to display the correlations between each MCA component and the original feature set:

![feat_cont](mca_1.png)
In order to make the heat map more readable, we decided to filter it to display only the top 2 and the bottom 2 contributors to each MCA component, to highlight only the most impactful features for each:

![feat_cont_gen](mca_2.png)

Lastly, to make feature identification even simpler, we plotted graphs for each MCA component highlighting the top 5 features contributing to them. In the figure, red represents a positive contribution and blue represents a negative contribution:

![each_mca_comp](mca_3.png)

These graphs will be used to analyze results from the models, to identify which features correspond to which MCA components.


## Hierarchical Clustering
![Dendrogram](hclustering.png)

The visualization provides us with possible natural groups in our dataset. Based on the dendrogram, the strongest natural groups appear to be either two or three clusters. 

We performed hierarchical clustering with all the features and with MCA components. We found that using MCA components significantly improved the model’s performance as it removed noise from the data and made the distinction between the data points more apparent. 

### Evaluation Metrics

|               | Before MCA (k=2) | Before MCA (k=3) | After MCA (k=2) | After MCA (k=3) |
|---------------|-------------------|------------------|-----------------|----------------|
| **Silhouette Score**     | 0.083736          | 0.0728045         | 0.291713        | 0.214026       |
| **Davies-Bouldin Score**  | 3.095933          | 3.596878          | 1.190206        | 1.519746       |
| **Fowles Mallow Score**   | 0.459663          | 0.392232          | 0.482935        | 0.385412       |

The Silhouette score measures separation and cohesion of clusters and ranges from [-1, 1]. A score of 1 indicates well-separated clusters with strong cohesion, while a score closer to -1 suggests poor clustering. Our silhouette score for two clusters is 0.29, indicating weak clustering. This could be due to poor feature selection, limiting the model’s ability to differentiate between groups, or too few samples, reducing the model’s ability to establish clear relationships within the data. 

The Davies-Bouldin score measures how separated and compact the clusters are. A score of 0 means perfect separation and < 1 is ideal. Our score of 1.19 indicates decent compactness. When k=3, there was slightly worse cluster separation. This may be indicating that although the clustering is tight, the points in the clusters may not be closely related or there may be significant overlap between two groups. 

This is likely the case because the Fowlkes-Mallow score – which quantifies similarity within clusters – is not very high at 0.48 for k=2 and 0.38 for k=3. Note that the score ranges from 0 to 1, with 1 indicating perfect clustering (high similarity within clusters and low similarity between clusters) and 0 indicating poor clustering. Interestingly enough, Fowlkes-Mallow score was lower for k=3 even though it appears that the data naturally grouped into three categories: not worried, somewhat worried, and very worried about COVID-19. This suggests we may need to reexamine our data to determine if, currently, the data better divides into 2 groups and what gaps exist that we may need to address.

### Future Steps
To improve the clustering, we may need to enhance the distinction within our data. We will experiment with decreasing/increasing the number of MCA components, which may result in improved feature selection. Additionally, will also implement SMOTE (Synthetic Minority Over-sampling Technique) to improve the quality and representativeness of the data by generating synthetic data points for any underrepresented classes, ensuring more balanced samples across all target labels. Finally, looking into other linkage methods for hierarchical clustering may also be beneficial. Currently, we are using Ward linkage, as it produces the most organized dendrogram, but testing other methods like complete and average linkage may reveal alternative natural groupings in the data


## Support Vector Machine (SVM)
To classify respondents’ perception of COVID-19, we implemented SVM classifiers on two versions of the data – one being the raw data, and the other being the MCA-transformed data.  

### SVM Performance on Raw Data

The SVM classifier (from the sklearn.svm library, using the SVC model) was trained using the complete raw dataset (after basic preprocessing and one-hot encoding, of course), meaning all 84 features contributed to the model. The data was split into 80% training and 20% testing sets using the train_test_split function from sklearn.model_selection.

For hyperparameter optimization, we used GridSearchCV, which exhaustively searches all combinations of hyperparameter values and selects the best one based on accuracy. This was done using 5-fold cross-validation, where the model is trained on 4 subsets and tested on the remaining 1, ensuring generalization and reducing overfitting. We optimized the C parameter, which controls model complexity, and gamma, which defines the influence of training points, both of which were tuned for the Radial Basis Function (RBF) kernel, chosen for its effectiveness in handling non-linear data.

The final SVM model was evaluated using standard accuracy metrics and ROC-AUC curves to assess its performance on the test set. Key quantitative metrics from our evaluation include a test accuracy of 56.0%, a Macro F1 Score of 0.41, and a Macro ROC AUC of 0.67. The complete breakdown of our metrics is included in the tables and ROC-AUC plot below:

_Class 0: Coronavirus is a serious illness and we should continue social distancing measures until we can safely relax them, but try to re-open as much as possible as soon as it is reasonably safe._

_Class 1: The disease is a large threat to the health of the nation that will force unconscionable choices if we do not all act together to socially distance for as long as needed even if that means great personal sacrifice._

_Class 2: This is all an overreaction. The disease is not that serious.  We should relax social distancing measure right away._


<table>
<tr>
<th>Classification Report</th>
<th>AUC Metrics</th>
</tr>
<tr>
<td>

| Class    | Precision | Recall | F1 Score | Support |
|----------|-----------|--------|----------|---------|
| Class 0  | 0.57      | 0.90   | 0.70     | 132     |
| Class 1  | 0.39      | 0.12   | 0.18     | 60      |
| Class 2  | 0.71      | 0.24   | 0.35     | 51      |
| **Macro Avg**  | 0.56      | 0.42   | 0.41     | 243     |
| **Weighted Avg**| 0.55      | 0.57   | 0.50     | 243     |

</td>
<td>

| Metric               | Value  |
|----------------------|--------|
| Class 0 AUC          | 0.61   |
| Class 1 AUC          | 0.69   |
| Class 2 AUC          | 0.74   |
| Macro-average AUC    | 0.67   |
| Micro-average AUC    | 0.76   |

</td>
</tr>
</table>


#### Classification Report
| Class    | Precision | Recall | F1 Score | Support |
|----------|-----------|--------|----------|---------|
| Class 0  | 0.57      | 0.90   | 0.70     | 132     |
| Class 1  | 0.39      | 0.12   | 0.18     | 60      |
| Class 2  | 0.71      | 0.24   | 0.35     | 51      |
| **Macro Avg**  | 0.56      | 0.42   | 0.41     | 243     |
| **Weighted Avg**| 0.55      | 0.57   | 0.50     | 243     |

#### AUC Metrics
| Metric               | Value  |
|----------------------|--------|
| Class 0 AUC          | 0.61   |
| Class 1 AUC          | 0.69   |
| Class 2 AUC          | 0.74   |
| Macro-average AUC    | 0.67   |
| Micro-average AUC    | 0.76   |

![multi_class_roc_curve](image_1.png)

Accuracy reflects the overall percentage of correct predictions, with 56.0% indicating moderate model performance.

The F1 score – capturing both the model’s ability to predict classes correctly and avoid missing instances that should have been classified – ranges from 0 to 1, with 1 being perfect and 0 indicating no correct classifications. The Macro F1 Score of 0.41 suggests that the model’s ability to balance precision and recall across all classes is limited, particularly for underrepresented classes. To account for class imbalances, the weighted average F1 score of 0.50 offers a more balanced view of the model’s performance, suggesting an improvement over the macro average, though there is still significant room for refinement. Looking at the individual classes, the precision, recall, and F1 scores reveal mixed performance: Class 0 performed the best with a precision of 0.57, recall of 0.90, and F1 score of 0.70. Class 1 exhibited significant challenges (precision: 0.39, recall: 0.12, F1 score: 0.18), indicating that the model struggled to correctly identify this class. Class 2 had higher precision (0.71) but a much lower recall (0.24), suggesting that the model does well in predicting Class 2 when it makes predictions (i.e., good true positive rate), but misses many instances of Class 2 (i.e., a high false negative rate).

Moving to ROC-AUC, the Macro ROC AUC value of 0.67 reflects the model’s ability to distinguish between classes. Since the micro-average AUC of 0.76 aggregates the contributions of all classes and treats each instance equally, it provides a clearer picture of overall performance, especially in the presence of class imbalances. This higher score indicates that the model performs better when the distribution of the entire dataset is considered, though there is still room for improvement.

The ROC curve visualizes these results by showing the trade-offs between the True Positive Rate (TPR) and False Positive Rate (FPR) for each class. Curves further from the diagonal (representing random guessing) indicate better performance. Class 2 (green) has the highest AUC (0.74) and is furthest from the diagonal, suggesting it is the easiest class for the model to separate. Class 1 (red) follows, with an AUC of 0.69 and positioned between Class 0 (blue), which has the lowest AUC (0.61) and is the least distinguishable. This pattern aligns with the precision and recall results, where Class 2 shows better precision but lower recall, and Class 0 shows good recall but lower precision.

### SVM Performance on MCA-Transformed Data

To explore potential improvements in the SVM model through feature reduction, we trained another SVM classifier using the MCA components, which reduced the feature space from 84 to 11. We calculated the same metrics in this analysis, and key quantitative results include a test accuracy of 58.0%, a Macro F1 Score of 0.44, and a Macro ROC AUC of 0.70. The complete breakdown of our metrics is included in the tables and ROC-AUC plot below:

#### Classification Report
| Class        | Precision | Recall | F1 Score | Support |
|--------------|-----------|--------|----------|---------|
| Class 0      | 0.58      | 0.92   | 0.71     | 130     |
| Class 1      | 0.61      | 0.17   | 0.27     | 63      |
| Class 2      | 0.65      | 0.22   | 0.33     | 50      |
| **Macro Avg**| 0.61      | 0.44   | 0.44     | 243     |
| **Weighted Avg** | 0.60  | 0.58   | 0.52     | 243     |

#### AUC Metrics
| Metric               | Value  |
|----------------------|--------|
| Class 0 AUC          | 0.65   |
| Class 1 AUC          | 0.68   |
| Class 2 AUC          | 0.76   |
| Macro-average AUC    | 0.70   |
| Micro-average AUC    | 0.77   |

![multi_class_roc_curve](image_2.png)
The analysis reveals that the SVM model trained on the MCA-transformed data shows moderate improvement over the non-MCA model. The accuracy increased by 2%, from 56.0% to 58.0%, indicating a slight overall improvement in performance.

The Macro F1 Score increased from 0.41 to 0.44, suggesting a modest improvement in balancing precision and recall across all classes, though it still indicates challenges with class imbalance. To account for the potentially uneven distribution of classes, the weighted average F1 score also increased slightly, from 0.50 to 0.52, reflecting a more balanced performance across the classes.

In terms of ROC-AUC, the Macro AUC improved from 0.67 to 0.70, indicating a slight enhancement in the model’s ability to distinguish between classes. The Micro AUC, which is potentially less sensitive to class imbalances, rose from 0.76 to 0.77, suggesting a marginal improvement in overall classification accuracy.

Looking at the individual classes, Class 2 (green) continues to perform the best in terms of AUC (0.76), followed by Class 1 (red, AUC 0.68), and Class 0 (blue, AUC 0.65), maintaining the same order as observed in the non-MCA model. Notably, the curves for each class in the ROC plot appear closer together compared to the non-MCA model. While the general shift of the curves slightly further from the diagonal suggests a slight improvement in the model’s ability to separate the classes, the overlap—especially between Class 1 and Class 0—indicates that the model still struggles to distinguish between these two classes in certain areas of the FPR/TPR space. This could be due to the reduction in preserved variance from the MCA transformation.

Overall, feature reduction through MCA shows some improvement in results. While the raw data model benefits from a larger set of features, the MCA model provides a more compact and potentially more generalizable feature set. The slight increases in accuracy, Macro F1, and Macro ROC AUC suggest that dimensionality reduction helps reduce overfitting and enhances model interpretability, though there is still substantial room for improvement. In future work, we will focus on further tuning the number of MCA components to determine if adding more components provides additional variance to better inform the model, or if reducing them further helps simplify the model. Given the potentially uneven distribution of the data and the better performance of metrics like weighted F1 and micro-ROC AUC, exploring rebalancing techniques such as SMOTE may be valuable. Additionally, we plan to evaluate alternative models (e.g., Logistic Regression) to enhance overall performance and robustness.

### Permutation Importance of MCA Components
[ADD INFORMATION]

![perm_imp_mca](image_3.png)




## Quantitative Metrics [probably remove this]
1. **F1-score** is particularly valuable when classes are imbalanced because it balances the trade-off between precision and recall. We aim to have an F1 score close to 1. 
2. **AUROC** measures how well the model ranks or separates the different classes across different thresholds, and it works well for multi-category classification and imbalanced data. AUROC of 0.5 indicates random guessing, while 1.0 indicates perfect discrimination. We aim to have an AUROC of near 1. 
3. **Silhouette** measures how well separated different clusters are and how cohesive points within the same clusters are, and works well for smaller datasets, like ours. We plan to use this metric along with the k-means model. We expect to have well clustered results, meaning we expect a score close to 1.

## Project Goals
If the model performs well, it will confirm that financial status is a robust indicator of COVID-19 attitudes and could catalyze transformative data-driven public health interventions that are scalable and can pave the way for policy shifts.

If the model performs poorly, we would pivot to methods like GMM, Random Forest, and XGBoost to see complex interactions between financial factors and COVID-19 perceptions that might have been missed. UMAP alongside PCA could be explored to capture complex interactions between the factors and perceptions.

## Expected Results
According to the current literature, we expect those who are more financially stable to be less worried about the virus and less likely to adhere to safety guidelines. We also expect our results to show that people working in industries hit the hardest to be more concerned about the pandemic regardless of income or insurance.

# References

[1] E. Díaz McConnell, C. M. Sheehan, and A. Lopez, “An intersectional and social determinants of health framework for understanding Latinx psychological distress in 2020: Disentangling the effects of immigration policy and practices, the Trump Administration, and COVID-19-specific factors,” Journal of Latinx Psychology, vol. 11, no. 1, pp. 1–20, 2023.

[2] D. Warmath, G. E. O’Connor, C. Newmeyer, and N. Wong, “Have I saved enough to social distance? The role of household financial preparedness in public health response,” J. Consum. Aff., vol. 56, no. 1, pp. 319–338, 2022.

[3] J. S. Trueblood, A. B. Sussman, D. O’Leary, and W. R. Holmes, “Financial constraint and perceptions of COVID-19,” Sci. Rep., vol. 13, no. 1, p. 3432, 2023.

# Additional Submission Requirements [add to this instead of creating a new one]

| Name        | Proposal Contributions |
| ----------- | ----------- |
| Riya        | Gantt chart, expected results, found dataset, set up GitHub, slides, GitHib Pages, Hierarchical Clustering       |
| Vedika      | Gantt chart, Project Goals, Dataset, slides        |
| Smera       | Introduction/Background, Problem Definition, GitHub pages, slides, Gantt chart, video        |
| Alex        | Data pre-processing, ML algorithms, quantitative metrics, slides, video        |
| Neeti       | Data pre-processing, ML algorithms, quantitative metrics, slides, video        |

## Gantt Chart

For a closer look at our Gantt Chart, please visit our [Google Sheet](https://docs.google.com/spreadsheets/d/1sjFytte-GPOq9NZwx4IS6aAhD6E0P-i3/edit?usp=sharing&ouid=107485642343437268493&rtpof=true&sd=true). 
![Gantt Chart](/assets/proposalganttchart.png){: .gantt-img }

## Video Presentation
You can view our video presentation on [YouTube](https://youtu.be/MDyM2xItiBo). Our presentation is also available on [Google Slides](https://docs.google.com/presentation/d/1B2bkujqyc6Nb2YeeNmBzmpjJ3HGh5ZLjmKWzUqO1b1s/edit?usp=sharing).

## Project Award Eligibility
We would like to be considered. 
