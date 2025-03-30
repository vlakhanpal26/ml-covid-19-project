# CS 7641 Group 16 Covid-19 Project

## GitHub Repository Guide

/Codes/: Directory for all models and their evals/visualizations
- /Codes/SVM_mca-3.ipynb: SVM model code applied to the data after the MCA transformation
- /Codes/SVM_rawdata.ipynb: SVM model code applied to the non-MCA transformed data
- /Codes/Data_cleaning.ipynb: Data cleaning script, including one-hot encoding, for the first half of the columns
- /Codes/clusters: Contains predicted clusters for hierarchical clustering with k=3, used for the Fowlkes-Mallow score evaluation
- /Codes/mca.ipynb: Code for applying Multiple Correspondence Analysis (MCA) to the data for dimensionality reduction
- /Codes/h_clustering.ipynb: Hierarchical clustering code for clustering the data and generating dendrograms
- /Codes/second_half_ohe.ipynb: Data cleaning script, including one-hot encoding, for the second half of the columns

/Data/: Directory for all data/csv files
- /Data/Rawdata.csv: Raw survey data, unprocessed
- /Data/final_df.csv: Combined one-hot encoded data with all columns except the target variable
- /Data/final_df_with_target.csv: Combined one-hot encoded data with all columns, including the target variable
- /Data/first_half_ohe.csv: One-hot encoded data with the first half of the columns
- /Data/mca_components.csv: Data exported after applying MCA, where the features are reduced to 11 MCA components
- /Data/second_half_ohe.csv: One-hot encoded data with the second half of the columns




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
