# CS 7641 Group 16 Covid-19 Project

## GitHub Repository Guide

/codes/: All modeling code, evaluation scripts, and visualizations.
- /codes/data_cleaning.ipynb: Initial data cleaning and preprocessing, including one-hot encoding, for the first half of the columns.
- /codes/second_half_ohe.ipynb:  Initial data cleaning and preprocessing, including one-hot encoding, for the first half of the columns.
- /codes/raw+smote_eda.ipynb: Exploratory data analysis on raw and SMOTE-augmented data following MCA, including tSNE and UMAP.
- /codes/mca.ipynb: Applies Multiple Correspondence Analysis (MCA) to reduce dimensionality.
- /codes/log_regression.ipynb: Logistic Regression model training and evaluation.
- /codes/random_forest.ipynb: Random Forest model training and evaluation.
- /codes/random_forest.py: Python script establishing pipeline for Random Forest model implementation and evaluation.
- /codes/smote.ipynb: Generates SMOTE-augmented dataset.
- /codes/SVM_final.ipynb: SVM  model training and evaluation.
- /codes/h_clustering.ipynb: Hierarchical clustering implementation and dendrogram generation.
- /codes/clusters/: Contains predicted clusters for hierarchical clustering with k=3, used for the Fowlkes-Mallow score evaluation.

/data/: Directory for all relevant data (CSV) files.
- /data/Rawdata.csv: Unprocessed raw survey dataset.
- /data/final_df.csv: Fully processed, one-hot encoded dataset excluding the target.
- /data/final_df_with_target.csv: Fully processed, one-hot encoded dataset including the target.	
- /data/first_half_ohe.csv: One-hot encoded data for the first half of the features.
- /data/second_half_ohe.csv: One-hot encoded data for the second half of the features.
- /data/df_smote_with_target.csv: Fully processed, one-hot encoded dataset after SMOTE applied, including the target.
- /data/mca_components.csv: MCA-transformed version of the raw (fully processed and encoded) dataset, preserving 75% variance.
- /data/mca_components_smote.csv: MCA-transformed version of the SMOTE dataset.
- /data/mca_components_smote_75.csv: MCA-transformed version of the SMOTE dataset, preserving 75% variance.
- /data/mca_components_smote_95.csv: MCA-transformed version of the SMOTE dataset, preserving 95% variance.

/docs/: Folder reserved for GitHub Pages integration (including Jekyll template, assets, etc.).

## GitHub Pages Guidance

### Running the Docker Container
- Run this command:
```bash
docker-compose up --build
```
- Go to [http://localhost:4000](http://localhost:4000) to see your live site.

### Updating the Page
- Edit only **[index.md](http://index.md)** or **another_page.md**.
- **Do not edit any other files**, including their corresponding `.html` versions.
- Save your changes and commit them using:
```bash
git add <file>
git commit -m "Your commit message"
git push
```
- Reload the locally hosted page in your browser to see the updates immediately.

### Pushing Changes to GitHub Pages
- If you have set up GitHub Pages correctly, your site will automatically build and update when you push changes.
- Updates may take a few seconds to reflect—this is normal.
