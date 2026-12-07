#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd

import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


df = pd.read_csv('Wholesale customers data.csv')
df_numeric = df.drop(['Channel', 'Region'], axis=1)

df_assoc = (df_numeric > df_numeric.median()).astype(bool)
frequent_itemsets = apriori(df_assoc, min_support=0.3, use_colnames=True)
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.2)

print("TOP 5 ASSOCIATION RULES")
top_rules = rules.sort_values('lift', ascending=False).head(5).copy()
top_rules[['support', 'confidence', 'lift']] = top_rules[['support', 'confidence', 'lift']].round(4)

print(top_rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].to_string())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_numeric)

wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)

print("\n CLUSTERING SUMMARY (Mean Spending per Cluster)")
summary = df.groupby('Cluster').mean().drop(['Channel', 'Region'], axis=1)
print(summary.round(2).to_string())

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(range(1, 11), wcss, marker='o')
plt.title('Elbow Method')
plt.xlabel('Number of Clusters')
plt.ylabel('WCSS')

plt.subplot(1, 2, 2)
scatter = plt.scatter(df['Milk'], df['Grocery'], c=df['Cluster'], cmap='viridis')
plt.title('Customer Segments')
plt.xlabel('Annual Milk Spending')
plt.ylabel('Annual Grocery Spending')
legend1 = plt.legend(*scatter.legend_elements(), title="Clusters", loc="upper right")
plt.gca().add_artist(legend1)

plt.tight_layout()
plt.show()