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
1.  We would use the **sklearn.decomposition.PCA** function from the scikit-learn library for feature selection. This step is crucial to ensure maximal performance on our dataset specifically because many of the questions are very similar so there is likely to be redundant information. 
2. We would use the **OneHotEncoder function** from the scikit-learn library to transform categories to binary encodings. One-hot encoding helps eliminate ordinality to make our data compatible with ML models that require numerical data. 
3. We would use **outlier elimination**, specifically interquartiles or z-scores to increase our  model stability and improve the overall performance in our models.

## ML Algorithms and Models
1. **K-Means** (sklearn.cluster.KMeans) is a clustering algorithm that partitions the data into k-clusters by minimizing within-cluster variance. This model would allow us to effectively identify natural groupings with simplicity and speed
2. **SVMs** (sklearn.svm.SVC) are classifiers that can handle high-dimensional data and complex boundaries by using kernel functions. This algorithm is known to work better in higher dimensions and can maximize the margin between prediction classes, providing a good generalization.
3. **Logistic regression** (sklearn.linear_model.LogisticRegression) is interpretable, fast, and can handle large datasets efficiently. This algorithm can be used as a baseline to compare with more complex models since logistic regression models are fast to train and provide interpretable coefficients that can be used to understand the influence of each feature.

# Results and Discussion

## Quantitative Metrics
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

# Additional Submission Requirements

| Name        | Proposal Contributions |
| ----------- | ----------- |
| Riya        | Gantt chart, expected results, found dataset, set up GitHub, slides, GitHib Pages       |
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
