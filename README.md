# Data mining projects

Two data mining studies done with a partner in a university Data Mining course (Winter 2026). Each folder has the Python script; the full write-ups are on [my portfolio](https://caroleyoussef.com/#ai-data).

## Heart disease classification
`heart-disease-classification/heart_disease.py`

Which classifier predicts heart disease best on the UCI Cleveland dataset, and what is it looking at?
- Cleans the 303 records to 297 and labels any disease as 1.
- 70/30 train/test split, with feature scaling fitted on the training data only.
- Compares logistic regression, decision tree, random forest, SVM and KNN.
- Logistic regression and SVM tie for best at 88.9% accuracy; random forest feature importance explains the predictions.

## Wholesale customer segmentation
`wholesale-segmentation/wholesale_segmentation.py`

Who are a wholesaler's 440 customer types, and which products should it bundle?
- Apriori association rules on above-median spending (top rule: 92% confidence, 1.85 lift).
- K-means on standardized spending, with k chosen by the elbow method, giving 3 segments.

## Run it
```bash
pip install pandas scikit-learn matplotlib seaborn mlxtend
python heart-disease-classification/heart_disease.py      # downloads the UCI data
cd wholesale-segmentation && python wholesale_segmentation.py
```
