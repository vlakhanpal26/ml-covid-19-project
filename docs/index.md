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
  - What & Why: MCA is a dimensionality reduction technique, similar to PCA, but better suited for categorical data. We used MCA because we had 84 initial features and only 1211 rows of data, and having so many features with relatively few samples could lead to overfitting. Applying MCA enables us to reduce the number of features while maintaining a significant portion of the original variance, which makes the model more generalizable and avoids overfitting without losing too much information.
  - How: We applied the MCA technique using the mca.MCA function from the MCA Python package. The feature reduction process took the original 84 features and compressed them into 11, preserving 75% of the original variance and aligning with the 10x rule (samples should be at least 10 times the number of features).
3. **Synthetic Minority Oversampling Technique (SMOTE)**
- What & Why: SMOTE is used to address class imbalances for minority classes and promotes balanced learning and generalizability across all categories. SMOTE is crucial for multi-class classification to avoid uneven performance.
- How: We used the SMOTE function from the imblean.over_sampling Python package. Before SMOTE there were 249, 649, and 313 data points for "Not worried", "Somewhat worried", and "Very worried" categories, respectively. After SMOTE, there were 649 data points in each category.

## ML Algorithms and Models
1. **Hierarchical Clustering**
  - What & Why: Hierarchical clustering is an unsupervised learning technique that groups data points based on similarity, producing a tree-like structure called a dendrogram. Although our target variable has three predefined labels, this method helps us explore whether the data naturally clusters into three distinct groups, as expected, or whether there are more or fewer groupings. By identifying the potential number of natural clusters that emerge, we can gain insights into how individuals’ financial circumstances correlate with their perception of COVID-19 and better understand the separability or overlap between the groups. This can help inform future decisions for data preprocessing, feature engineering, or model selection/design.
  - How: We used the scipy.cluster.hierarchy package to apply hierarchical clustering and visualize the results with a dendrogram. After clustering, we “cut” the dendrogram into three clusters, given we have three expected perception classes (not worried, somewhat worried, or very worried about COVID-19). This clustering helped us understand the structure of the data and could inform how we distinguish these categories.
2. **Logistic Regression**
  - What & Why: Logistic regression is a simple and effective classification algorithm that models the probability of an event occurring using the sigmoid function. We chose logistic regression as a starting point due to its simplicity and training speed, making it a good baseline model for comparison with more complex methods. It is particularly useful for multi-class classification and also provides interpretable coefficients, helping us understand the impact of each feature on the final prediction. 
-   How: We plan to implement logistic regression using sklearn.linear_model.LogisticRegression, applying softmax and cross-entropy loss to handle multi-class classification. Each category will be treated as a separate class, and the model will output probabilities for each class, allowing us to determine the final predicted category based on the highest probability.
3. **Support Vector Machine (SVM)**
  - What & Why: SVM is a powerful classifier that finds the hyperplane that best separates the classes in high-dimensional spaces. We chose SVM because it performs well with high-dimensional data and complex feature spaces. SVM maximizes the margin between classes, which helps with generalization, especially in cases like ours where there might be complex decision boundaries due to diverse perceptions of COVID-19. Additionally, SVM is robust to overfitting, which is important given our limited sample size, and it can be regularized if necessary to improve performance.
  - How: We implemented SVM using the sklearn.svm.SVC function. The model was trained on the data both with and without MCA applied,andthe SVM classifier was then used to predict the perception of COVID-19.
4. ## Random Forest ##
  - What & Why: Random forest is a supervised algorithm that aggregates predictions from ensemble of decisions tress to boost accuracy and limit overfitting. We chose random forest because it excels in capturing nonlinear relationships in high-dimensional data and can reveal relative feature importance across model, unlike our some of our previous models.
  - How: We used the sklearn.ensemble.RandomForestClassifier function from the scikit-learn Python package and GridSearchCV to tune the hyperparameters via 5-fold cross-validation considering accuracy.



# Results and Discussion

## Multiple Correspondence Analysis (MCA)

Given our data began with 84 features and only 1211 samples, we chose to apply the mca.MCA method to the preprocessed dataset to reduce dimensionality and identify underlying patterns in the categorical data. The following scree plot was generated to visualize how much variance is captured by each MCA component, helping us evaluate how effectively the transformation summarizes the original data:

![scree_plot_mca](assets/scree_plot.png)

As expected, the first 10–15 components capture the majority of the variance in our dataset, as shown in the scree plot. To determine how many components to retain, we experimented with different variance thresholds and ultimately chose to preserve 75% of the total variance because this threshold corresponds to retaining 11 MCA components, adhering to the 10x rule, which recommends having at least 10 times as many data samples as features—in our case, with roughly 1,200 samples, 11 features was a suitable upper limit. This choice aims to provide a strong balance between preserving informative structure in the data while reducing feature dimensionality. 

We then generated the following heat map to interpret the correlations between each MCA component and the original feature set:

![feat_cont](assets/mca_1.png)

As indicated by the legend, darker red values represent strong positive correlations between features and MCA components, while darker blue values indicate strong negative correlations. Given the large number of features (84) we filtered the heatmap to show only the top two and bottom two contributing features for each MCA component. This helped improve readability and allowed us to focus on the most impactful relationships without overwhelming the visualization.

![feat_cont_gen](assets/mca_2.png)

Lastly, we also plotted bar charts for each MCA component, highlighting the top five contributing features. This was done to better visualize which original survey variables had the greatest influence on each component. In the figure, red bars represent positive contributions and blue bars represent negative contributions, consistent with the color scheme used in the earlier heatmap.

![each_mca_comp](assets/mca_3.png)

On their own, these visualizations simply reveal how features group within components, which offers limited insight. However, our intention was to revisit these graphs after identifying which MCA components significantly impacted model performance. This allowed us to trace meaningful model behavior back to real-world features. For example, we expand on the interpretation of specific components in depth within our SVM analysis below.

## TODO: MCA for 75% and 95 variane preserved, meantion this ##

## Hierarchical Clustering
![Dendrogram](assets/hclustering.png)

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

## Logistic Regression ##




## Support Vector Machine (SVM)
To classify respondents’ perception of COVID-19, we implemented SVM classifiers on two versions of the data – one being the raw data, and the other being the MCA-transformed data.  

### SVM Performance on Raw Data

The SVM classifier (from the sklearn.svm library, using the SVC model) was trained using the complete raw dataset (after basic preprocessing and one-hot encoding, of course), meaning all 84 features contributed to the model. The data was split into 80% training and 20% testing sets using the train_test_split function from sklearn.model_selection.

For hyperparameter optimization, we used GridSearchCV, which exhaustively searches all combinations of hyperparameter values and selects the best one based on accuracy. This was done using 5-fold cross-validation, where the model is trained on 4 subsets and tested on the remaining 1, ensuring generalization and reducing overfitting. We optimized the C parameter, which controls model complexity, and gamma, which defines the influence of training points, both of which were tuned for the Radial Basis Function (RBF) kernel, chosen for its effectiveness in handling non-linear data.

The final SVM model was evaluated using standard accuracy metrics and ROC-AUC curves to assess its performance on the test set. Key quantitative metrics from our evaluation include a test accuracy of 56.0%, a Macro F1 Score of 0.41, and a Macro ROC AUC of 0.67. The complete breakdown of our metrics is included in the tables and ROC-AUC plot below:

#### Legend
_Class 0: Coronavirus is a serious illness and we should continue social distancing measures until we can safely relax them, but try to re-open as much as possible as soon as it is reasonably safe._

_Class 1: The disease is a large threat to the health of the nation that will force unconscionable choices if we do not all act together to socially distance for as long as needed even if that means great personal sacrifice._

_Class 2: This is all an overreaction. The disease is not that serious.  We should relax social distancing measure right away._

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
| **Macro-average AUC**   | 0.67   |
| **Micro-average AUC**    | 0.76   |


![multi_class_roc_curve](assets/image_1.png)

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
| **Macro-average AUC**    | 0.70   |
| **Micro-average AUC**    | 0.77   |

![multi_class_roc_curve](assets/image_2.png)

The analysis reveals that the SVM model trained on the MCA-transformed data shows moderate improvement over the non-MCA model. The accuracy increased by 2%, from 56.0% to 58.0%, indicating a slight overall improvement in performance.

The Macro F1 Score increased from 0.41 to 0.44, suggesting a modest improvement in balancing precision and recall across all classes, though it still indicates challenges with class imbalance. To account for the potentially uneven distribution of classes, the weighted average F1 score also increased slightly, from 0.50 to 0.52, reflecting a more balanced performance across the classes.

In terms of ROC-AUC, the Macro AUC improved from 0.67 to 0.70, indicating a slight enhancement in the model’s ability to distinguish between classes. The Micro AUC, which is potentially less sensitive to class imbalances, rose from 0.76 to 0.77, suggesting a marginal improvement in overall classification accuracy.

Looking at the individual classes, Class 2 (green) continues to perform the best in terms of AUC (0.76), followed by Class 1 (red, AUC 0.68), and Class 0 (blue, AUC 0.65), maintaining the same order as observed in the non-MCA model. Notably, the curves for each class in the ROC plot appear closer together compared to the non-MCA model. While the general shift of the curves slightly further from the diagonal suggests a slight improvement in the model’s ability to separate the classes, the overlap—especially between Class 1 and Class 0—indicates that the model still struggles to distinguish between these two classes in certain areas of the FPR/TPR space. This could be due to the reduction in preserved variance from the MCA transformation.

Overall, feature reduction through MCA shows some improvement in results. While the raw data model benefits from a larger set of features, the MCA model provides a more compact and potentially more generalizable feature set. The slight increases in accuracy, Macro F1, and Macro ROC AUC suggest that dimensionality reduction helps reduce overfitting and enhances model interpretability, though there is still substantial room for improvement. In future work, we will focus on further tuning the number of MCA components to determine if adding more components provides additional variance to better inform the model, or if reducing them further helps simplify the model. Given the potentially uneven distribution of the data and the better performance of metrics like weighted F1 and micro-ROC AUC, exploring rebalancing techniques such as SMOTE may be valuable. Additionally, we plan to evaluate alternative models (e.g., Logistic Regression) to enhance overall performance and robustness.

### Permutation Importance of MCA Components
To better interpret the importance of individual features in the SVM model, we performed a permutation importance analysis on the MCA components. This method involved shuffling each MCA component one at a time and assessing the impact on model accuracy. The components that, when shuffled, caused a significant drop in accuracy are considered highly influential to the SVM’s decision-making process. For example, X1 showed the largest drop in accuracy (over 0.03), indicating it is the most important component for the model’s predictions. Similarly, X2 also caused a noticeable drop, suggesting it is another crucial component. On the other hand, X7, X3, and X10 exhibited smaller or even negative drops, implying that they may have a minimal impact on the model or might even hinder performance slightly, potentially indicating less relevance or redundancy.

To understand what these MCA components represent in terms of the original features, we can return to our examination of the top 5 contributing features for each component. For the purpose of the following analysis, we focus on only the top 3.

- X1 was the most influential component for the classifier. It was strongly characterized by an inverse relationship with being a child, and direct relationships with being pregnant and having recently accessed food from a soup kitchen. This suggests that higher X1 scores may reflect individuals who are likely adults and experiencing some degree of economic hardship or vulnerability. The contrast between being not a child and being in a caregiving or financially stressed position likely creates a clear profile associated with higher concern about COVID-19 – possibly explaining X1’s strong predictive power.
- X2 was also among the most important components. It was shaped by inverse relationships with having no opinion on both personal and general healthcare affordability, and a direct relationship with being a senior. In other words, higher X2 values may represent older individuals with more clearly formed opinions about healthcare access – a profile that may align with heightened COVID-19 risk and awareness. The combination of age and healthcare engagement likely makes this profile very informative for distinguishing between worry levels.
- X7, by contrast, had little to no positive influence on model accuracy and may have even hindered performance slightly. Interestingly, it includes several features also found in X1 and X2: being a child (with a direct relationship), and having no opinion on both personal and general healthcare affordability (with inverse relationships). Notably, “being a child” contributes positively in X7, whereas it contributed negatively in X1, highlighting a reversal in how the feature is interpreted. Meanwhile, the two “no opinion” features have the same directional influence as in X2, yet X7 remains far less important. This suggests that while the features themselves might be relevant, the way they are combined and weighted together in this component may dilute their predictive power. Overall, X7 seems to capture a younger, less engaged group that lacks strong opinions on healthcare – an ambiguous profile that likely does not align cleanly with any specific COVID-19 perception category, and therefore offers little value in improving model accuracy.
- X3 also had limited predictive value. It was shaped by inverse relationships with losing health insurance due to job loss and having someone close lose a job – features that would typically signal personal financial disruption. It also included a direct relationship with having no opinion on general healthcare affordability – a direction opposite to what was observed in X2. This combination suggests that higher X3 values may represent individuals who are both economically stable and disengaged from broader healthcare policy. Because this profile lacks clear indicators of vulnerability or concern, it may offer little information relevant to differentiating COVID-19 perception levels – hence its weak impact on the model’s performance.
- X10 was among the least impactful components in the model. It was shaped by an inverse relationship with working more hours since the start of the COVID crisis, a direct relationship with Medicare as a primary source of health coverage, and an inverse relationship with Medicare plus a supplemental plan or Medicare Advantage. These features reflect both economic and healthcare-related experiences—such as not experiencing increased work demands and relying on basic government-supported insurance without additional coverage. This combination may signal relative financial and healthcare stability, rather than heightened vulnerability or concern, which makes it less informative in predicting levels of COVID-19 perception. The absence of a strong or distinctive signal likely explains X10’s limited contribution to the SVM model’s predictive performance.

​​In summary, this analysis of MCA component importance highlights which latent feature combinations are most predictive of COVID-19 perception and which contribute little or introduce noise. Components like X1 and X2 captured clear, interpretable profiles – such as older individuals with healthcare concerns or economically vulnerable adults – that aligned with strong model performance. In contrast, X7, X3, and X10 included overlapping but ambiguously combined features that lacked clear directional signals, limiting their utility. Moving forward, these insights may help inform future feature engineering and dimensionality reduction decisions. We plan to continue leveraging our MCA components and apply these findings to additional models, such as logistic regression, to further improve performance and interpretability.

![perm_imp_mca](assets/image_3.png)

<!-- HTML Prediction Viewer-->
<h3>Prediction Viewer</h3>

<!-- Center Body -->
<div style="text-align: center;">
  <!-- Dropdown -->
  <select id="profileSelect" onchange="updateProfile()" style="padding: 6px; font-size: 16px;">
    <option value="0">Wealthy, employer-insured, received stimulus and unemployment (Not Worried)</option>
    <option value="2">Young, lost job and insurance, received stimulus and subsidized plan (Somewhat Worried)</option>
    <option value="8">Low-income, on Medicaid, received no stimulus, meal insecure (Very Worried)</option>
  </select>

  <!-- Chart image, centered below dropdown -->
  <div style="margin-top: 10px;">
    <img id="chartImage" src="assets/sample0.png" width="500" style="display: block; margin: 0 auto;" />
  </div>

  <!-- Text profile, also centered -->
  <p id="profileText" style="margin-top: 8px; font-size: 15px; color: #333;">
    This sample represents a wealthy, middle-aged individual with employer-sponsored insurance and high satisfaction with healthcare affordability. Though they were furloughed, they received both a government check and unemployment benefits, and have access to food assistance, which likely offsets economic concerns.
  </p>
</div>

<!-- Script -->
<script>
  const profiles = {
    0: {
      img: "assets/sample0.png",
      text: "This sample represents a wealthy, middle-aged individual with employer-sponsored insurance and high satisfaction with healthcare affordability. Though they were furloughed, they received both a government check and unemployment benefits, and have access to food assistance, which likely offsets economic concerns and general worry regarding COVID-19."
    },
    2: {
      img: "assets/sample2.png",
      text: "This sample represents a young adult from a lower-middle class background who lost both their job and insurance and has recently visited a soup kitchen. However, they now have a subsidized marketplace plan, received a government check, and express no major concern about the broader economy, which may explain why their worry level is more moderate."
    },
    8: {
      img: "assets/sample8.png",
      text: "This sample represents an adult on Medicaid who was furloughed, receives no stimulus or unemployment, and reports meal insecurity, pregnancy, and low income ($20K–$50K annually). Despite being somewhat satisfied with their personal healthcare coverage, their financial instability and strong concern about worsening economic conditions likely drive high worry."
    }
  };

  function updateProfile() {
    const val = document.getElementById("profileSelect").value;
    document.getElementById("chartImage").src = profiles[val].img;
    document.getElementById("profileText").textContent = profiles[val].text;
  }
</script>

## Project Goals
If the model performs well, it will confirm that financial status is a robust indicator of COVID-19 attitudes and could catalyze transformative data-driven public health interventions that are scalable and can pave the way for policy shifts.

If the model performs poorly, we would pivot to methods like GMM, Random Forest, and XGBoost to see complex interactions between financial factors and COVID-19 perceptions that might have been missed. UMAP alongside PCA could be explored to capture complex interactions between the factors and perceptions.

## Expected Results
According to the current literature, we expect those who are more financially stable to be less worried about the virus and less likely to adhere to safety guidelines. We also expect our results to show that people working in industries hit the hardest to be more concerned about the pandemic regardless of income or insurance.

# References

[1] E. Díaz McConnell, C. M. Sheehan, and A. Lopez, “An intersectional and social determinants of health framework for understanding Latinx psychological distress in 2020: Disentangling the effects of immigration policy and practices, the Trump Administration, and COVID-19-specific factors,” Journal of Latinx Psychology, vol. 11, no. 1, pp. 1–20, 2023.

[2] D. Warmath, G. E. O’Connor, C. Newmeyer, and N. Wong, “Have I saved enough to social distance? The role of household financial preparedness in public health respgit puonse,” J. Consum. Aff., vol. 56, no. 1, pp. 319–338, 2022.

[3] J. S. Trueblood, A. B. Sussman, D. O’Leary, and W. R. Holmes, “Financial constraint and perceptions of COVID-19,” Sci. Rep., vol. 13, no. 1, p. 3432, 2023.

# Additional Submission Requirements

| Name        | Proposal Contributions |
| ----------- | ----------- |
| Riya        | Gantt Chart, Expected Results, Found Dataset, Set Up GitHub, Slides, GitHub Pages, Hierarchical Clustering, Hierarchical Clustering Visualization |
| Vedika      | Gantt Chart, Project Goals, Dataset, Slides, Method Selection, One Hot Encoding, SVM, SVM Hyperparameter Tuning, SVM Visualization |
| Smera       | Introduction/Background, Problem Definition, GitHub Pages, Slides, Gantt Chart, Video, MCA, MCA Visualizations And Analysis, SVM Visualizations And Analysis, Method Selection And Rationale, GitHub Repository Management |
| Alex        | Data Pre-processing, ML Algorithms, Quantitative Metrics, Slides, Video, Data Cleaning, One Hot Encoding, GitHub Repository Management, Final Dataset Creation |
| Neeti       | Data Pre-processing, ML Algorithms, Quantitative Metrics, Slides, Video, MCA, MCA Visualizations |

## Gantt Chart

For a closer look at our Gantt Chart, please visit our [Google Sheet](https://docs.google.com/spreadsheets/d/1E1p70RDD56d0I94hZAmpB6Yi8sk8Odf7/edit?usp=sharing&ouid=103694429117780372609&rtpof=true&sd=true).
![Ganett Chart](assets/midterm_gc.png)


## Video Presentation
You can view our video presentation on [YouTube](https://youtu.be/MDyM2xItiBo). Our presentation is also available on [Google Slides](https://docs.google.com/presentation/d/1B2bkujqyc6Nb2YeeNmBzmpjJ3HGh5ZLjmKWzUqO1b1s/edit?usp=sharing).

## Project Award Eligibility
We would like to be considered. 
