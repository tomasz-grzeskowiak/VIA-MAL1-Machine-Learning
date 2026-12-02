# Machine Learning 1 — coursework notebooks

Six machine-learning assignments from the course **Machine Learning 1** at VIA University College
(BEng Software Engineering, specialisation in Machine Learning and AI Engineering), done in cooperation with my classmate [Mario Iliescu](https://github.com/MarioIliescu).
Each notebook goes from data preparation to model evaluation and ends with a short conclusion.

![k-means clusters of Danish election candidates projected onto the first two principal components](assets/kmeans-candidates.png)

| # | Notebook | Problem | Methods | Result |
|---|---|---|---|---|
| 01 | [EV car prices](01-ev-car-prices/ev-car-prices.ipynb) | Regression and classification | Normal equation from scratch, OLS, Ridge, Lasso, Elastic Net, kNN | R² 0.58 (Elastic Net); kNN up to 91% accuracy for cheap vs expensive |
| 02 | [Candidate Test 2022, part 1](02-candidate-test-2022-part-1/candidate-test-2022-part-1.ipynb) | Multi-class classification | Descriptive analysis, Decision Tree, Random Forest, Gradient Boosting | Random Forest predicts the party from the answers with 89% test accuracy |
| 03 | [Mushroom classification](03-mushroom-classification/mushroom-classification.ipynb) | Binary classification | Data preparation, Logistic Regression, train / validation / test, precision–recall and ROC curves, LOOCV | Recall 0.99 for poisonous mushrooms, F1 0.76, ROC AUC 0.83 |
| 04 | [Exoplanet detection](04-exoplanet-detection/exoplanet-detection.ipynb) | Classification | Missing values, IQR outliers, correlation and low-variance filtering, scaling, Logistic Regression, SVM | About 83% test accuracy (Logistic Regression) and 82% (SVM) |
| 05 | [Sentiment analysis](05-sentiment-analysis/sentiment-analysis.ipynb) | Binary text classification | Bag-of-words (10,000 words), dense neural network in TensorFlow / Keras | 85.4% test accuracy on movie reviews |
| 06 | [Candidate Test 2022, part 2](06-candidate-test-2022-part-2/candidate-test-2022-part-2.ipynb) | Unsupervised learning | PCA, k-means with the elbow method, hierarchical clustering, DBSCAN | PC1 explains 46% of the variance; candidates form five clusters |

<p>
  <img src="assets/party-positions-pca.png" width="32%" alt="Average party positions on the first two principal components" />
  <img src="assets/mushroom-roc.png" width="32%" alt="ROC curve of the mushroom classifier" />
  <img src="assets/sentiment-learning-curves.png" width="32%" alt="Training and validation loss of the sentiment model" />
</p>

## Tools

Python · pandas · NumPy · scikit-learn · SciPy · Matplotlib · seaborn · TensorFlow / Keras · Jupyter

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

The notebooks keep their outputs, so every result and chart can be read on GitHub without running anything.

## Data

Included in this repository:

- `03-mushroom-classification/secondary_data.csv`: the Secondary Mushroom Dataset by D. Wagner, D. Heider and G. Hattab (2021), UCI Machine Learning Repository, licensed under CC BY 4.0.
- `04-exoplanet-detection/exoplanet_dataset.csv`: the Kepler Objects of Interest cumulative table from the NASA Exoplanet Archive, DOI [10.26133/NEA4](https://doi.org/10.26133/NEA4).

Not included, because the files were provided by the course: the car price data (01), the Candidate Test 2022 data from DR and TV2 (02 and 06) and the movie reviews (05).
Each of those folders has a `DATA.md` with the file names to place next to the notebook if you want to run it.

## Author

Tomasz Grześkowiak · [LinkedIn](https://www.linkedin.com/in/tomasz-grzeskowiak)

The assignments were done by me in cooperation with my classmate [Mario Iliescu](https://github.com/MarioIliescu). Assignment descriptions and parts of the starter code come from the course.
