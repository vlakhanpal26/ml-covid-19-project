---
layout: default
title: "Prediction of COVID-19 Perception Using Personal Financial Circumstances"
description: "CS 7641 Group 16"
---

## Table of Contents
- [Introduction and Background](#introduction-and-background)
- [Problem Definition](#problem-definition)
- [Methods](#methods)
  - [Data Preprocessing](#data-preprocessing)
  - [ML Algorithms and Models](#ml-algorithms-and-models)
- [Quantitative Metrics](#quantitative-metrics)
- [Data Preprocessing](#data-preprocessing)
  - [Synthetic Minority Oversampling Technique (SMOTE)](#synthetic-minority-oversampling-technique-smote)
  - [Multiple Correspondence Analysis (MCA)](#multiple-correspondence-analysis-mca)
- [Results and Discussion](#results-and-discussion)
  - [Hierarchical Clustering](#hierarchical-clustering)
  - [Logistic Regression](#logistic-regression)
  - [Support Vector Machine (SVM)](#support-vector-machine-svm)
- [Expected Results](#expected-results)
- [References](#references)
- [Additional Submission Requirements](#additional-submission-requirements)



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
- What & Why: One-hot encoding is used to convert categorical variables into a numerical form. It creates binary columns for each category, removing any ordinality in the data. This is necessary because machine learning algorithms generally require numerical input and cannot handle categorical variables directly without assuming any inherent ranking or order between categories, which could introduce bias. For example, if a survey question provides multiple options for financial status (e.g., “employed”, “unemployed”, “student”), one-hot encoding transforms these options into separate columns, each representing a choice with a binary value (1 for selected, 0 for not selected).
- How: We used Pandas to apply one-hot encoding, editing the survey data manually where appropriate by assigning columns for possible responses. For example, when encoding birth year data, we grouped respondents into age categories based on their age in 2021 (e.g., “teenager,” “adult,” “senior”) to reduce the number of unique values. This preprocessing helped ensure the data was transformed into a numerical format compatible with machine learning models.

2. **Multiple Correspondence Analysis (MCA)**
- What & Why: MCA is a dimensionality reduction technique, similar to PCA, but better suited for categorical data. We used MCA because our raw data had 84 initial features and only 1211 rows of data, and having so many features with relatively few samples could lead to overfitting. Similarly, after applying SMOTE, we still had 84 features but now 1947 rows of data, creating a comparable issue. Applying MCA enables us to reduce the number of features while maintaining a significant portion of the original variance, which makes the model more generalizable and avoids overfitting without losing too much information.
- How: We applied MCA using the mca.MCA function from the Python MCA package. For the raw dataset (n = 1211), we reduced 84 features to 11 components, preserving 75% of the original variance and satisfying the 10x rule (at least 10 samples per feature). These components were interpretable and allowed us to visualize feature groupings using bar plots and heatmaps, which helped us link top components back to meaningful survey variables. We then applied the same approach to the SMOTE-balanced dataset (n = 1947) to explore how MCA would perform on synthetic data. We generated two reduced versions: one with 9 components preserving 75% of variance to mirror the raw data, and another with 36 components preserving 95% of variance to test whether higher information retention improved model performance. Visualizations were omitted for the SMOTE sets, since exploratory data analysis was less relevant for synthetic samples. Still, using multiple MCA-reduced datasets allowed us to compare model outcomes across different feature sets and identify tradeoffs between interpretability and performance.

3. **Synthetic Minority Oversampling Technique (SMOTE)**
- What & Why: SMOTE is a technique used to generate synthetic examples for underrepresented classes by creating new data points along the lines connecting existing minority class neighbors. We used SMOTE because our target variable (COVID-19 concern) had a severe class imbalance: the majority of responses fell into the “Somewhat Worried” category, while the “Not Worried” and “Very Worried” classes were significantly smaller. This imbalance risked biasing the model toward the majority class and reducing its ability to accurately classify minority categories. By applying SMOTE, we aimed to create a more balanced dataset, enabling the model to learn more evenly across all levels of COVID-19 concern and improve generalizability.
- How: We used the SMOTE function from the imblearn.over_sampling Python package to oversample the two minority classes in the training set. This increased our sample size from 1211 to 1947, with each class now equally represented. This balanced dataset was then used as input for both our baseline and MCA-reduced models to evaluate how class balancing affected model performance.


## ML Algorithms and Models
**Hierarchical Clustering**
- What & Why: Hierarchical clustering is an unsupervised learning technique that groups data points based on similarity, producing a tree-like structure called a dendrogram. Although our target variable has three predefined labels, this method helps us explore whether the data naturally clusters into three distinct groups, as expected, or whether there are more or fewer groupings. By identifying the potential number of natural clusters that emerge, we can gain insights into how individuals’ financial circumstances correlate with their perception of COVID-19 and better understand the separability or overlap between the groups. This can help inform future decisions for data preprocessing, feature engineering, or model selection/design.
- How: We used the scipy.cluster.hierarchy package to apply hierarchical clustering and visualize the results with a dendrogram. This was done on the raw dataset (84 features), the raw MCA-reduced dataset (11 components, 75% variance) and the SMOTE-balanced MCA dataset (9 components, also preserving 75% variance). In all cases, we “cut” the resulting dendrogram into three clusters, given we have three expected perception classes (not worried, somewhat worried, or very worried about COVID-19). Comparing cluster structure across the datasets helped us assess the extent of class separability present in the natural data and how both feature reduction and synthetic balancing may have influenced underlying data patterns.

**Logistic Regression**
- What & Why: Logistic regression is a simple and effective classification algorithm that models the probability of an event occurring using the sigmoid function. We chose logistic regression as a starting point due to its simplicity and training speed, making it a good baseline model for comparison with more complex methods. It is particularly useful for multi-class classification and also provides interpretable coefficients, helping us understand the impact of each feature on the final prediction. 
- How: We implemented logistic regression using the SGDClassifier model from sklearn.linear_model with a 'log_loss' setting to support multi-class classification. The model was trained across all five dataset versions: the raw data, MCA-reduced raw data, SMOTE-balanced data, and two MCA-reduced SMOTE datasets (preserving 75% and 95% variance, respectively). For each input, the model generated class probabilities, with the final prediction corresponding to the category with the highest probability. This setup allowed us to evaluate logistic regression’s performance as a simple baseline across varying data structures.


**Support Vector Machine (SVM)**
- What & Why: SVM is a powerful classifier that finds the hyperplane that best separates the classes in high-dimensional spaces. We chose SVM because it performs well with high-dimensional data and complex feature spaces. SVM maximizes the margin between classes, which helps with generalization, especially in cases like ours where there might be complex decision boundaries due to diverse perceptions of COVID-19. Additionally, SVM is robust to overfitting, which is important given our limited sample size, and it can be regularized if necessary to improve performance.
- How: We implemented SVM using the sklearn.svm.SVC function and trained it across five different versions of the dataset: the raw data, MCA-reduced raw data, SMOTE-balanced data, and two MCA-reduced SMOTE datasets (preserving 75% and 95% variance, respectively). In addition to classification, we used SVM in conjunction with permutation importance on the MCA-reduced raw dataset to identify which components most influenced predictive accuracy. This analysis helped us trace back key components to original survey features and better understand which financial and healthcare factors most impacted COVID-19 perception.
  
**Random Forest**
- What & Why: Random Forest is a supervised ensemble learning method that aggregates predictions from multiple decision trees to improve accuracy and reduce overfitting. It excels at capturing nonlinear relationships and interactions in high-dimensional data, which is valuable for modeling complex datasets like ours, where COVID-19 perceptions may be shaped by many interacting factors. Additionally, Random Forest models can provide estimates of feature importance, offering interpretability by highlighting which variables most influence predictions.
- How: We implemented Random Forest using sklearn.ensemble.RandomForestClassifier and trained it on all five datasets: the raw data, MCA-reduced raw data, SMOTE-balanced data, and two MCA-reduced SMOTE datasets (preserving 75% and 95% variance, respectively). For each input, the model generated class probabilities by averaging predictions across the ensemble of decision trees. We also extracted three example cases to build a visualization tool that displays prediction probabilities alongside each person’s profile, helping us interpret how different features may drive the model’s decisions. This approach allowed us to evaluate performance across different data structures and gain additional insight through the model’s internal feature importance metrics.

# Quantitative Metrics 
**Hierarchical Clustering**
- Silhouette Score: Measures how well each data point fits within its cluster (cohesion) and how distinct the clusters are from each other (separation). Ranges from [-1, 1], where a score of 1 indicates well-separated clusters with strong cohesion, and a score closer to -1 suggests poor clustering. 
- Davies-Bouldin Score: Evaluates the average similarity between clusters by assessing intra-cluster compactness and inter-cluster separation. A score of 0 means perfect separation, and <1 is ideal.
- Fowlkes-Mallows Score: Assesses the similarity between true labels and clustering results. Ranges from [0, 1], where a score closer to 1 suggests better alignment.
- Adjusted Random Index: Evaluates the similarity between two clusters. Ranges from [-1,1], where 1 means perfect dissimilarity between clusters and -1 indicating extremely poor separation likely caused by extremely poor labeling. 

**Logistic Regression, SVM, and Random Forest**
- F1: Captures both the model’s ability to predict classes correctly and avoid missing instances that should have been classified by calculating the harmonic mean of precision and recall. Ranges from 0 to 1, with 1 being perfect and 0 indicating no correct classifications. 2 * ((Precision * Recall) / (Precision + Recall))
    - Precision: Gives the proportion of true positives to the amount of total positives the model predicts. TP/(TP + FP) 
    - Recall: Gives the proportion of true positive predictions from all actual positive samples in the dataset. TP/(TP + FN)
    - Macro F1 Avg. vs. Weighted F1 Avg.: The weighted average represents a way to account for class imbalances that may skew the macro average, potentially offering a more balanced view of the model’s performance.
- AUC-ROC (Area Under the Receiver Operating Characteristic Curve): Measures how well the model distinguishes between classes across all possible thresholds. 
    - ROC Curves: ROC curves visualize results by showing the trade-offs between the True Positive Rate (TPR) and False Positive Rate (FPR) for each class. Curves further from the diagonal (at 0.5 AUC, representing random guessing) indicate better performance. 
    - AUC: Provides a single scalar value representing the model’s overall ability to distinguish between classes. Ranges from [0, 1], with a score closer to 1 indicating good quality of classification.
    - Macro-AUC vs Micro-AUC: Micro aggregates the contributions of all classes and treats each instance equally, potentially providing a clearer picture of overall performance compared to macro, especially in the presence of class imbalances. 
- Accuracy: Reflects the overall percentage of correct predictions. (TP + TN) / (TP + FP + TN + FN)


# Data Preprocessing 

## Synthetic Minority Oversampling Technique (SMOTE) 

We used the imblearn.over_sampling.SMOTE method to balance the dataset by generating synthetic samples for underrepresented classes. This was necessary because exploration of our data and initial results revealed our target variable was heavily imbalanced, with the majority of respondents falling in the "Somewhat Worried" class Without balancing, models could become biased toward this dominant class and perform poorly on minority categories (i.e, "Not Worried" and "Very Worried"). SMOTE helped ensure that all perception categories were better represented during training, improving model fairness, generalizability, and performance.

**_[INSERT SMOTE GRAPH]_
**_
## Multiple Correspondence Analysis (MCA)

Given our raw data began with 84 features and only 1211 samples, we chose to apply the mca.MCA method to the preprocessed dataset to reduce dimensionality and identify underlying patterns in the categorical data. The following scree plot was generated to visualize how much variance is captured by each MCA component, helping us evaluate how effectively the transformation summarizes the original data:

![scree_plot_mca](assets/scree_plot.png)

As expected, the first 10–15 components capture the majority of the variance in our dataset, as shown in the scree plot. To determine how many components to retain, we experimented with different variance thresholds and ultimately chose to preserve 75% of the total variance because this threshold corresponds to retaining 11 MCA components, adhering to the 10x rule, which recommends having at least 10 times as many data samples as features – in our case, with roughly 1,200 samples, 11 features was a suitable upper limit. This choice aims to provide a strong balance between preserving informative structure in the data while reducing feature dimensionality. 

We repeated this same transformation on the SMOTE-balanced dataset (n = 1,947) to ensure consistent preprocessing across datasets. For the SMOTE version, we generated two reduced versions: one preserving 75% variance (9 components) to match the raw configuration, and another preserving 95% variance (36 components) to evaluate the impact of higher information retention on model performance.

Note that the visualizations that follow (i.e., the heatmaps and bar charts) were generated only for the raw dataset. Since the SMOTE datasets consist of synthetic samples, and our focus at that stage was on modeling rather than further exploratory analysis, we chose to omit visualizations for those versions; including them could potentially highlight artificial patterns or redundancies that do not reflect real-world insights. Instead, we limited exploratory visualizations to the raw dataset, where the MCA outputs were grounded in real responses and could be used later to trace model behavior back to original survey features.

The following heat map was generated to interpret the correlations between each MCA component and the original feature set:

![feat_cont](assets/mca_1.png) _**[INSERT HEATMAP??]**_

As indicated by the legend, darker red values represent strong positive correlations between features and MCA components, while darker blue values indicate strong negative correlations. Given the large number of features (84) we filtered the heatmap to show only the top two and bottom two contributing features for each MCA component. This helped improve readability and allowed us to focus on the most impactful relationships without overwhelming the visualization.

![feat_cont_gen](assets/mca_2.png) **[INSERT HEATMAP]**__

Lastly, we also plotted bar charts for each MCA component, highlighting the top five contributing features. This was done to better visualize which original survey variables had the greatest influence on each component. In the figure, red bars represent positive contributions and blue bars represent negative contributions, consistent with the color scheme used in the earlier heatmap.

![each_mca_comp](assets/mca_3.png) _**[INSERT BAR CHART]
**_

On their own, these visualizations simply reveal how features group within components, which offers limited insight. However, our intention was to revisit these graphs after identifying which MCA components significantly impacted model performance. This allowed us to trace meaningful model behavior back to real-world features. For example, we expand on the interpretation of specific components in depth within our SVM analysis below.

# Results and Discussion

## Hierarchical Clustering 

To explore potential groupings within the data, we applied hierarchical clustering to identify natural clusters based on respondents’ financial circumstances and their perception of COVID-19. We performed the clustering on the raw dataset (84 features), the raw MCA-reduced dataset (11 components, 75% variance) and the SMOTE-balanced MCA dataset (9 components, also preserving 75% variance) and then evaluated the results using common clustering metrics. We used the ward linkage method and investigated two-clusterings and three-clusterings. The dendrograms for raw data and SMOTE + 75% MCA are shown below.

### Analysis: Clustering and Separability Metrics ###

Below are the dendrograms for the raw data, SMOTE data, and MCA(75) + SMOTE data, respectively . Note that the overal structure of the dendrograms did not change drastically. 

#### Raw Data
![hgram_raw_final](assets/hgram_raw_final.png) 
#### SMOTE Data
![hgram_raw_final](assets/hgram_smote_final.png) 
#### SMOTE + MCA Data
![hgram_mca_smote_final](assets/hgram_mca_smote_final.png)


Based on the dendrograms, we observed that the strongest natural groupings seem to fall into either two or three clusters. We compare the Silhouette score, Davies-Bouldin score, Fowlkes Mallow score, and Adjusted Random Index of all five models below to identify how different preprocessing methods impacted the clusterings and determine the best performing models. 

<table cellspacing="0" cellpadding="6">
  <thead>
    <tr>
      <th rowspan="2">Metric</th>
      <th colspan="5">k = 2</th>
      <th colspan="5" style="border-left: 3px solid black;">k = 3</th>
    </tr>
    <tr>
      <th>Raw</th>
      <th>MCA (75%)</th>
      <th>SMOTE</th>
      <th>SMOTE + MCA (75%)</th>
      <th>SMOTE + MCA (95%)</th>
      <th>Raw</th>
      <th>MCA (75%)</th>
      <th>SMOTE</th>
      <th>SMOTE + MCA (75%)</th>
      <th>SMOTE + MCA (95%)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Silhouette Score</td>
      <td>0.0837</td>
      <td>0.293</td>
      <td>0.123</td>
      <td>0.319</td>
      <td>0.242</td>
      <td>0.0728</td>
      <td>0.214</td>
      <td>0.0684</td>
      <td>0.217</td>
      <td>0.175</td>
    </tr>
    <tr>
      <td>Davies-Bouldin Score</td>
      <td>3.096</td>
      <td>1.189</td>
      <td>2.603</td>
      <td>1.131</td>
      <td>1.474</td>
      <td>3.597</td>
      <td>1.526</td>
      <td>3.674</td>
      <td>1.512</td>
      <td>1.547</td>
    </tr>
    <tr>
      <td>Fowlkes Mallow Score</td>
      <td>0.4597</td>
      <td>0.483</td>
      <td>0.481</td>
      <td>0.0455</td>
      <td>0.452</td>
      <td>0.392</td>
      <td>0.385</td>
      <td>0.378</td>
      <td>0.368</td>
      <td>0.410</td>
    </tr>
    <tr>
      <td>Adjusted Rand Index</td>
      <td>0.0227</td>
      <td>0.0227</td>
      <td>0.0622</td>
      <td>0.0356</td>
      <td>0.0587</td>
      <td>0.0260</td>
      <td>0.0312</td>
      <td>0.0656</td>
      <td>0.0480</td>
      <td>0.0667</td>
    </tr>
  </tbody>
</table>


Our silhouette score for two clusters and three clusters was 0.0837 and 0.0728, respectively. Such low silhouette scores indicate extremely weak clustering although k=2 was marginally better, suggesting that the data may more naturally divide into two groups rather than three. For k=2, the Davies-Bouldin score was 3.096, indicating decent compactness. When k=3, there was marginally better cluster separation at 3.597. The Fowlkes-Mallow score, which measures similarity between clusters, was at 0.459 for k=2 but 0.385 for k=3. Note that the score ranges from 0 to 1, with 1 indicating perfect clustering (high similarity within clusters and low similarity between clusters) and 0 indicating poor clustering. Interestingly enough, 

Such poor clustering could be due to too few samples, reducing the model’s ability to establish clear relationships within the data or poor feature selection, limiting the model’s ability to differentiate between groups. We further explored these potential causes by performing SMOTE and MCA on our data. With SMOTE, we found that the two-cluster model’s performance improved whereas the three-cluster-model performed worse, likely because SMOTE introduced noise to already noisy data. Two-clustering likely performed better with SMOTE because SMOTE filled in the gaps in the data. However, it is worth pointing out that with SMOTE, the Adjusted Random Index was better for k=3, suggesting that despite the clustering being better in k=2, points were incorrectly clustered. 

We also performed MCA to investigate if it was the number of features that was negatively impacting clustering. We found that for both k=2 and k=3, MCA substantially improved performance. This is likely due to the fact that MCA removed noise from the data, making it easier to cluster. The accuracy of the predictions, in particular, was much higher, although it is worth pointing out that compactness decreased, indicating that even though performance improved that data points do not strongly cluster together. 

### Analysis: t-SNE and UMAP 

#### Results
| Embedding Method        | Silhouette Score |
|-------------------------|------------------|
| t-SNE (75% variance)    | -0.0203          |
| t-SNE (95% variance)    | -0.0172          |
| UMAP (75% variance)     | -0.0237          |
| UMAP (95% variance)     | -0.0194          |

t-SNE on MCA (75% variance)
**[INSERT IMAGE]
[INSERT IMAGE]**

Figures above show the corresponding scatter plots; colours denote “Not Worried”, “Somewhat Worried”, and “Very Worried” respondents.

No visually distinct regions appear for any class. Quantitatively, both embeddings yield negative silhouette values, indicating that, on average, observations lie closer to members of other classes than to members of their own class.

The absence of separable structure in both t‑SNE and UMAP projections suggests that the worry labels do not correspond to latent clusters in the underlying feature space after capturing 75 % of categorical variance. Additional experiments retaining 95 % variance (not shown) produced similarly negative silhouettes, confirming that the remaining 20 % of inertia consists largely of noise with respect to class separability.

This finding explains the weak dendrogram partitions obtained with agglomerative clustering: the data simply lack geometric cohesion along the worry dimension. Consequently, subsequent analyses focus on supervised techniques that can exploit subtle, high‑dimensional boundaries rather than expecting unsupervised algorithms to recover distinct groups.

### Conclusion 

Overall we found that a combination of SMOTE and MCA performed the best because SMOTE filled gaps in the data, improving the clustering of minority classes while MCA removed noise from the data making the points easier to cluster. However, across all models, the clustering was not very strong possibly because there is nonlinearity in the data. To further explore this, we ran the data on models that are suitable for non-linear data and in fact found that those models performed better. 


## Logistic Regression 

As a baseline supervised model, we implemented logistic regression on all five versions of our dataset: the raw data, MCA-reduced raw data, SMOTE-balanced data, and two MCA-reduced SMOTE datasets (preserving 75% and 95% of the original variance, respectively). In all cases, we trained a logistic regression classifier using the SGDClassifier model from sklearn.linear_model, with a 'log_loss' setting to support multi-class classification. The dataset was split into a 60% training / 40% testing split using train_test_split from sklearn.model_selection. We used the SGDClassifier instead of traditional LogisticRegression to manually control learning dynamics and simulate a training loop. We chose a low learning rate (learning_rate = "constant" and eta0 = 0.0001), high max iterations (max_iter = 1000), and tight convergence tolerance (tol = 1e-10, max_iter = 1000) to promote gradual, stable learning and closely monitor convergence behavior over time.

All models were evaluated using the standard accuracy metrics and ROC-AUC curves to assess performance on the test set, the results of which are shown below.

### Analysis of Standard Metrics on All Models ###

#### Metrics
<table cellspacing="0" cellpadding="6" border="1" style="border-collapse: collapse;">
  <thead>
    <tr>
      <th>Metric</th>
      <th>Raw</th>
      <th>Raw MCA (75%)</th>
      <th style="border-: 6px solid black;">SMOTE</th>
      <th>SMOTE MCA (95%)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Accuracy</td>
      <td>0.60</td>
      <td>0.56</td>
      <td style="border-: 6px solid black;">0.63</td>
      <td>0.55</td>
    </tr>
    <tr>
      <td>Predictions &gt; 50% Confidence</td>
      <td>0.77</td>
      <td>0.66</td>
      <td style="border-: 6px solid black;">0.71</td>
      <td>0.31</td>
    </tr>
    <tr style="border-top: 2px solid black;">
      <td style="border-: 6px solid black;">Not Worried ROC-AUC</td>
      <td style="border-: 6px solid black;">0.63</td>
      <td style="border-: 6px solid black;">0.64</td>
      <td style="border-: 6px solid black; border-: 6px solid black;">0.82</td>
      <td style="border-: 6px solid black;">0.71</td>
    </tr>
    <tr>
      <td>Somewhat Worried ROC-AUC</td>
      <td>0.67</td>
      <td>0.66</td>
      <td style="border-: 6px solid black;">0.79</td>
      <td>0.74</td>
    </tr>
    <tr>
      <td>Very Worried ROC-AUC</td>
      <td>0.71</td>
      <td>0.66</td>
      <td style="border-: 6px solid black;">0.82</td>
      <td>0.71</td>
    </tr>
    <tr>
      <td>Micro-avg AUC</td>
      <td>0.76</td>
      <td>0.74</td>
      <td style="border-: 6px solid black;">0.81</td>
      <td>0.72</td>
    </tr>
  </tbody>
</table>



### Class-wise Precision, Recall, and F1 Scores

<table cellspacing="0" cellpadding="6" border="1" style="border-collapse: collapse;">
  <thead>
    <tr>
      <th>Class</th>
      <th>Metric</th>
      <th>Raw</th>
      <th>Raw MCA</th>
      <th>SMOTE</th>
      <th>SMOTE MCA (75%)</th>
      <th>SMOTE MCA (95%)</th>
    </tr>
  </thead>
  <tbody>
    <tr style="border-top: 2px solid black;">
      <td rowspan="3">Not Worried</td>
      <td>Precision</td>
      <td>0.49</td>
      <td>0.00</td>
      <td>0.68</td>
      <td>0.55</td>
      <td>0.61</td>
    </tr>
    <tr>
      <td>Recall</td>
      <td>0.33</td>
      <td>0.00</td>
      <td>0.62</td>
      <td>0.53</td>
      <td>0.56</td>
    </tr>
    <tr>
      <td>F1</td>
      <td>0.40</td>
      <td>0.00</td>
      <td>0.65</td>
      <td>0.54</td>
      <td>0.58</td>
    </tr>

    <tr style="border-top: 2px solid black;">
      <td rowspan="3">Somewhat Worried</td>
      <td>Precision</td>
      <td>0.64</td>
      <td>0.56</td>
      <td>0.63</td>
      <td>0.50</td>
      <td>0.51</td>
    </tr>
    <tr>
      <td>Recall</td>
      <td>0.85</td>
      <td>0.99</td>
      <td>0.63</td>
      <td>0.34</td>
      <td>0.38</td>
    </tr>
    <tr>
      <td>F1</td>
      <td>0.73</td>
      <td>0.72</td>
      <td>0.63</td>
      <td>0.41</td>
      <td>0.44</td>
    </tr>

    <tr style="border-top: 2px solid black;">
      <td rowspan="3">Very Worried</td>
      <td>Precision</td>
      <td>0.51</td>
      <td>0.40</td>
      <td>0.60</td>
      <td>0.50</td>
      <td>0.52</td>
    </tr>
    <tr>
      <td>Recall</td>
      <td>0.26</td>
      <td>0.02</td>
      <td>0.64</td>
      <td>0.67</td>
      <td>0.69</td>
    </tr>
    <tr>
      <td>F1</td>
      <td>0.34</td>
      <td>0.03</td>
      <td>0.62</td>
      <td>0.57</td>
      <td>0.59</td>
    </tr>



    <tr style="border-top: 4px solid black;">
      <td rowspan="3">Macro Avg.</td>
      <td>Precision</td>
      <td>0.55</td>
      <td>0.48</td>
      <td>0.63</td>
      <td>0.51</td>
      <td>0.55</td>
    </tr>
    <tr>
      <td>Recall</td>
      <td>0.48</td>
      <td>0.34</td>
      <td>0.63</td>
      <td>0.51</td>
      <td>0.54</td>
    </tr>
    <tr>
      <td>F1</td>
      <td>0.49</td>
      <td>0.25</td>
      <td>0.63</td>
      <td>0.50</td>
      <td>0.54</td>
    </tr>
    <tr style="border-top: 2px solid black;">
      <td rowspan="3">Weighted Avg.</td>
      <td>Precision</td>
      <td>0.58</td>
      <td>0.60</td>
      <td>0.64</td>
      <td>0.51</td>
      <td>0.55</td>
    </tr>
    <tr>
      <td>Recall</td>
      <td>0.60</td>
      <td>0.56</td>
      <td>0.63</td>
      <td>0.51</td>
      <td>0.55</td>
    </tr>
    <tr>
      <td>F1</td>
      <td>0.57</td>
      <td>0.41</td>
      <td>0.63</td>
      <td>0.50</td>
      <td>0.54</td>
    </tr>
  </tbody>
</table>


We found that the worst performing model was SMOTE + MCA with 75 percent variance preserved possibly because MCA introduced more complexity into the data that the model was not able to comprehend. The best performing model was SMOTE with 63 percent accuracy. This model performed the best likely because SMOTE balanced the data and allowed for better generalizability in minority classes. To further prove this point, if we compare the models that ran on raw data and SMOTE data, we see that SMOTE drastically improved performance across all metrics particularly for the minority classes--not worried and very worried. 

Examining the AUC-ROC curves of the worst and best models (below), we see that in comparison to the SMOTE + 75% MCA models, the curves in the SMOTE model notably shift outward, meaning that SMOTE logistic regression is better at distinguishing false positives from true positives across all categories. However for both the best and worst performing models, the AUC-ROC curves are far from ideal, suggesting that logistic regression may not be the most optimal classifier for our data. 

![worst_roc_curve_logistic_final](assets/worst_roc_curve_logistic_final.png)
![best_roc_curve_logistic_final](assets/best_roc_curve_logistic_final.png)

This is further supported by the fact that the loss curves (shown below) plateaued early on in training despite training the models on 1000 epochs. The models are unable to fully learn from the data indicating that the data has a nonlinear and nonseparable nature.

![loss_curve_worst_final](assets/loss_curve_worst_final.png)
![loss_curve_best_final](assets/loss_curve_best_final.png)


### Conclusion 

As a result, while logistic regression served as a baseline model, it highlighted the need for more robust classifiers like SVM or Random Forest which are better suited for data with complex relationships. It also highlighted that although COVID greatly impacted individuals’ personal finances, there is a complex relationship between insurance and personal finance circumstances and attitude towards the coronavirus pandemic.
____________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________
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
____________________________________________________________________________________________________________________________________________________________________________________

# Conclusion and Future Steps

## Final Conclusions
Initially, we expected that individuals who are more financially stable would be less likely to worry about the virus, and that those with insurance would be less likely to adhere to safety guidelines; however, our conclusions suggest that the relationship between financial circumstances and attitudes toward COVID-19 may be more complex. While personal financial situations do play a role, attitudes are shaped by a variety of intersecting factors, highlighting the need for a more nuanced understanding of public health behavior.

## Future Steps

Several extensions of this project could take place to enhance both model performance and interpretability:
- Logistic Regression Tuning: We could conduct cross‑validation over a grid of learning rates and epoch counts to optimize training dynamics. Additionally, we could test multiple penalty terms (e.g., L1, L2, ElasticNet) to attempt to regularize the model appropriately for this high-dimensional, categorical setting.
- Random Forest Variants: We could explore more randomized ensemble approaches such as ExtraTreesClassifier to reduce overfitting and improve generalization, particularly when handling noisy or correlated input variables.
- Additional Model Families: We could experiment with gradient boosting methods (e.g., XGBoost, LightGBM), neural networks (if data volume supports), and ensemble stacking to better capture nonlinear interactions that may underlie complex attitude formation.
- Dataset Expansion: We could incorporate external data sources – such as regional, behavioral, or environmental indicators – to test whether broader contextual features improve prediction of COVID‑19 attitudes and reduce latent biases.


# References

[1] E. Díaz McConnell, C. M. Sheehan, and A. Lopez, “An intersectional and social determinants of health framework for understanding Latinx psychological distress in 2020: Disentangling the effects of immigration policy and practices, the Trump Administration, and COVID-19-specific factors,” Journal of Latinx Psychology, vol. 11, no. 1, pp. 1–20, 2023.

[2] D. Warmath, G. E. O’Connor, C. Newmeyer, and N. Wong, “Have I saved enough to social distance? The role of household financial preparedness in public health respgit puonse,” J. Consum. Aff., vol. 56, no. 1, pp. 319–338, 2022.

[3] J. S. Trueblood, A. B. Sussman, D. O’Leary, and W. R. Holmes, “Financial constraint and perceptions of COVID-19,” Sci. Rep., vol. 13, no. 1, p. 3432, 2023.

# Additional Submission Requirements

| Name   | Contribution                                                                 |
|--------|-----------------------------------------------------------------------------|
| Smera  | Data Preparation (SMOTE), Logistic Regression Implementation/Visuals/Analysis, SVM Visuals/Analysis, Random Forest Visuals, Presentation and Report |
| Riya   | Hierarchical Clustering Implementation/Visuals/Analysis, Logistic Regression Implementation/Visuals/Analysis, Presentation and Report |
| Neeti  | Data Preparation (MCA), Random Forest Implementation/Visuals/Analysis, Presentation and Report |
| Alex   | Data Preparation (OHE), tSNE/UMAP Implementation/Visuals/Analysis, Presentation and Report |
| Vedika | Data Preparation (OHE), SVM Implementation/Visuals/Analysis, Presentation and Report |


## Gantt Chart

For a closer look at our Gantt Chart, please visit our [Ganett Chart](https://docs.google.com/spreadsheets/d/1E1p70RDD56d0I94hZAmpB6Yi8sk8Odf7/edit?usp=sharing&ouid=103694429117780372609&rtpof=true&sd=true)
![gchart](assets/ganett_final.png)


## Video Presentation
You can view our video presentation on [YouTube](https://youtu.be/MDyM2xItiBo). Our presentation is also available on [Google Slides](https://docs.google.com/presentation/d/1B2bkujqyc6Nb2YeeNmBzmpjJ3HGh5ZLjmKWzUqO1b1s/edit?usp=sharing).

## Project Award Eligibility
We would like to be considered. 
