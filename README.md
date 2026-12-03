# Supermarket_KNN_KMeans_WITH_Metrics
Supermarket customers in Google Colab: KNN classification, K-Means clustering &amp; simple recommendations on a tiny 12-customer fictional dataset. 
# Supermarket Customers — KNN, K-Means & Recommendations

Beginner Google Colab exercise: classify a new customer with KNN, discover groups with K-Means, and suggest products with Nearest Neighbours.



## Learning goals

1. Classify a new customer with KNN (supervised)
2. Discover customer groups with K-Means (unsupervised)
3. Find similar customers and suggest products (NearestNeighbours)

`KNeighborsClassifier` is supervised. `KMeans` is unsupervised. `NearestNeighbors` searches for similarity without predicting a class.

## Dataset

Created directly in the notebook — no CSV needed.

- **Rows:** 12 customers: Ana, Bruno, Emma, Gabriela, Carla, David, Francisco, Hugo, Ines, Joao, Lara, Miguel
- **Features (4):** `fruit_eur`, `snacks_eur`, `drinks_eur`, `household_eur` — monthly spending in €
- **Label (KNN only):** `customer_type` — `Healthy`, `Snacks`, `Essentials`
- **For recommendations:** `favorite_product`

## What the notebook does

### 1. Create + explore
Dataset is built with `pd.DataFrame`. `df.shape` = (12, 7)

### 2. KNN classification — supervised
Predict an existing category from the 3 nearest customers.

```python
X = df[["fruit_eur", "snacks_eur", "drinks_eur", "household_eur"]]
y = df["customer_type"]
knn = KNeighborsClassifier(n_neighbors=3)
