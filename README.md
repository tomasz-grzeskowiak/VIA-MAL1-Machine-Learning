# Machine Learning 1: coursework notebooks

Six machine-learning assignments from the course **Machine Learning 1 (MAL1)** at VIA University College, part of the BEng in Software Engineering with a specialisation in Machine Learning and AI Engineering. I did them in cooperation with my classmate [Mario Iliescu](https://github.com/MarioIliescu).

Together they cover the whole first course in machine learning: regression, classification, model evaluation, a first neural network and unsupervised learning. Each notebook goes from raw data to a model and its evaluation, explains the choices in plain words along the way, and ends with a short conclusion and its limitations.

![k-means clusters of Danish election candidates projected onto the first two principal components](assets/kmeans-candidates.png)

## At a glance

| # | Notebook | Question | Methods | Result |
|---|---|---|---|---|
| 01 | [EV car prices](01-ev-car-prices/ev-car-prices.ipynb) | What does a used electric car cost? | Normal equation from scratch, OLS, Ridge, Lasso, Elastic Net, kNN | R² 0.58 (Elastic Net); kNN tells cheap from expensive with 91 % accuracy |
| 02 | [Candidate Test 2022, part 1](02-candidate-test-2022-part-1/candidate-test-2022-part-1.ipynb) | Can a candidate's answers reveal their party? | Descriptive analysis, Decision Tree, Random Forest, Gradient Boosting | Random Forest: 89 % test accuracy |
| 03 | [Mushroom classification](03-mushroom-classification/mushroom-classification.ipynb) | Is a mushroom edible or poisonous? | Missing values, one-hot encoding, Logistic Regression, PR and ROC curves, cross-validation, LOOCV | Recall 0.99 for poisonous mushrooms, ROC AUC 0.83 |
| 04 | [Exoplanet detection](04-exoplanet-detection/exoplanet-detection.ipynb) | Is a Kepler signal a planet, a candidate or a false alarm? | IQR outliers, correlation and low-variance filtering, scaling, Logistic Regression, SVM | 83 % (Logistic Regression) and 82 % (SVM) test accuracy |
| 05 | [Sentiment analysis](05-sentiment-analysis/sentiment-analysis.ipynb) | Is a movie review positive or negative? | Bag-of-words, dense neural network in TensorFlow / Keras, dropout, early stopping | 85.4 % test accuracy |
| 06 | [Candidate Test 2022, part 2](06-candidate-test-2022-part-2/candidate-test-2022-part-2.ipynb) | What structure hides in the candidates' answers? | PCA, k-means with the elbow method, hierarchical clustering, DBSCAN | One axis explains 46 % of the variance; candidates form five clusters |

The notebooks keep their outputs, so every result and chart can be read on GitHub without running anything.

## What the notebooks show

- **Data preparation before models.** Missing values, outliers, skewed features, categorical encoding and scaling, with medians, modes and scalers fitted on the training data only to avoid leakage.
- **Honest evaluation.** Train, validation and test sets, cross-validation and Leave-One-Out, and the test set used once at the end.
- **The right metric for the problem.** Recall when a missed poisonous mushroom is the worst mistake, precision, recall and F1 per class when the classes are unbalanced, R² and RMSE for prices.
- **From scratch, then with libraries.** Linear regression with the normal equation in NumPy before scikit-learn, to see what the library does.
- **Unsupervised learning with care.** No single right answer: clusters are read against party labels only after the fact.

## The assignments

### 01 · EV car prices: regression and kNN

**Question.** Predict the price of a used electric car in DKK from its specifications, and compare regression methods.

**Approach.** A linear regression solved with the normal equation in NumPy, then OLS, Ridge, Lasso and Elastic Net in scikit-learn on standardised features, with the regularisation strength tuned over a range of values. For the second part the price becomes a classification target (cheap or expensive), solved with kNN over different values of k and distance metrics.

**Result.** The from-scratch model on unscaled data failed (negative R²), which showed why scaling matters. On scaled data Elastic Net explained most of the variation (R² 0.58), and all models agreed that the model year matters most. kNN reached 91 % accuracy with k = 10 and Manhattan distance.

<img src="assets/ev-price-correlation.png" width="560" alt="Correlation of every car feature with the price">

### 02 · Candidate Test 2022, part 1: who votes like whom

**Question.** The Danish broadcasters DR and TV2 asked the candidates of the 2022 general election the same political questions. How do the parties differ, and can a candidate's answers predict their party?

**Approach.** Descriptive analysis first: age, how often candidates answer with a strong opinion, and disagreement within and between parties. Then three multi-class classifiers on the answers: a Decision Tree, a Random Forest and Gradient Boosting, compared on train and test accuracy.

**Result.** The Random Forest predicted the party with 89 % test accuracy and the same accuracy on the training data, so it did not overfit. Gradient Boosting reached 96 % on the training data but only 86 % on the test data, and a single Decision Tree 74 %.

<img src="assets/party-internal-disagreement.png" width="720" alt="Average disagreement between candidates of the same party">

### 03 · Mushroom classification: when one mistake is worse than another

**Question.** Classify mushrooms as edible or poisonous from features such as cap shape, colour and stem size.

**Approach.** Columns with too many missing values are dropped, the rest imputed, categorical features one-hot encoded and numbers scaled, all inside one preprocessing function fitted on the training data. Logistic Regression with class weights, evaluated with confusion matrices, precision-recall and ROC curves, k-fold cross-validation and Leave-One-Out.

**Result.** A poisonous mushroom predicted as edible is the dangerous mistake, so the model is tuned for recall on the poisonous class: 0.99, at the cost of a lower precision (0.61). ROC AUC 0.83. The notebook explains why accuracy alone would hide this trade-off.

<img src="assets/mushroom-roc.png" width="420" alt="ROC curve of the mushroom classifier">

### 04 · Exoplanet detection: preprocessing decides the result

**Question.** NASA's Kepler mission flagged thousands of signals that might be planets. Classify each one as a false positive, a candidate or a confirmed exoplanet.

**Approach.** 9,564 observations with 49 columns. Identifier columns removed, missing values handled, outliers checked with the IQR, strongly correlated (above 0.8) and almost constant features dropped, skewed features transformed and the data scaled. Logistic Regression as the baseline and an SVM with an RBF kernel and balanced class weights, compared on a validation set before one final test.

**Result.** 83 % test accuracy for Logistic Regression and 82 % for the SVM. Per-class metrics show the real difficulty: false positives are rare after preprocessing, and candidates and confirmed planets are easily confused.

<img src="assets/exoplanet-confusion-svm.png" width="560" alt="Confusion matrix of the SVM on the test set">

### 05 · Sentiment analysis: a first neural network

**Question.** Classify IMDb movie reviews as positive or negative.

**Approach.** The text becomes numbers with a bag-of-words of the 10,000 most frequent words. A dense neural network in TensorFlow / Keras with one hidden layer, dropout, SGD and early stopping, followed by predictions on sentences I wrote myself.

**Result.** 85.4 % accuracy on the test reviews, with training and validation accuracy close to each other (87 % and 86 %). The limitation is stated plainly: a bag-of-words ignores word order, so negation and sarcasm are hard.

<img src="assets/sentiment-learning-curves.png" width="460" alt="Training and validation loss of the sentiment model">

### 06 · Candidate Test 2022, part 2: finding structure without labels

**Question.** Without telling the model the parties, what structure is there in 867 candidates' answers to 49 questions?

**Approach.** PCA to find the main political axes and how many components keep most of the information. Then three clustering methods: k-means with the elbow method, hierarchical clustering with four linkage methods, and DBSCAN. Finally, distances between elected candidates in PCA space.

**Result.** The first principal component alone explains 46 % of the variance, and the party averages spread out along it; 26 components keep about 90 %. k-means finds five clusters of candidates, and the party labels, added only afterwards, show which parties share a cluster.

<p>
  <img src="assets/party-positions-pca.png" width="49%" alt="Average party positions on the first two principal components">
  <img src="assets/kmeans-elbow.png" width="40%" alt="Elbow method for choosing the number of k-means clusters">
</p>

## Tools

Python · pandas · NumPy · scikit-learn · SciPy · Matplotlib · seaborn · TensorFlow / Keras · Jupyter

## Run locally

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter lab
```

macOS / Linux: `source .venv/bin/activate` instead of the second line.

Notebooks 03 and 04 run as they are. The others need course data that is not in this repository (see below).

## Repository structure

```
01-ev-car-prices/               regression and kNN (data not included, see DATA.md)
02-candidate-test-2022-part-1/  descriptive analysis and party classification (DATA.md)
03-mushroom-classification/     logistic regression and evaluation, data included
04-exoplanet-detection/         preprocessing, logistic regression and SVM, data included
05-sentiment-analysis/          bag-of-words and a neural network (DATA.md)
06-candidate-test-2022-part-2/  PCA and clustering (DATA.md)
assets/                         charts for this README, taken from the notebooks
requirements.txt
```

## Data

Included in this repository:

- `03-mushroom-classification/secondary_data.csv`: the Secondary Mushroom Dataset by D. Wagner, D. Heider and G. Hattab (2021), UCI Machine Learning Repository, licensed under CC BY 4.0.
- `04-exoplanet-detection/exoplanet_dataset.csv`: the Kepler Objects of Interest cumulative table from the NASA Exoplanet Archive, DOI [10.26133/NEA4](https://doi.org/10.26133/NEA4).

Not included, because the files were provided by the course: the car price data (01), the Candidate Test 2022 data from DR and TV2 (02 and 06) and the movie reviews (05). Each of those folders has a `DATA.md` with the file names to place next to the notebook if you want to run it.

## Author

Tomasz Grześkowiak · [Portfolio](https://tomasz-grzeskowiak.github.io/) ([this project in my portfolio](https://tomasz-grzeskowiak.github.io/#/project/ml-coursework)) · [LinkedIn](https://www.linkedin.com/in/tomasz-grzeskowiak)

The assignments were done by me in cooperation with my classmate [Mario Iliescu](https://github.com/MarioIliescu). Assignment descriptions and parts of the starter code come from the course.
