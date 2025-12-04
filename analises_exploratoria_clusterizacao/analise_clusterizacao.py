
# Aqui foi feito uma analise de clusterizacao para identificar um numero de clusters
# sensato, é necessario saber o numero de clusters para que usar esse numero
# na tecnica de Balanceamento com Clustericacao KNNsmote 

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from collections import Counter
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# %%
dados_km = pd.read_csv('C:\dtf\CSs\practice\ml_scoring_credit\data\default_of_credit_card_clients.csv')

# %%
dados_minoritaria = dados_km[dados_km['default payment next month']==1]

# %%
dados_minoritaria = dados_minoritaria.iloc[:, 1:24]

# %%
scaler = StandardScaler()
X_scaled = scaler.fit_transform(dados_minoritaria)

# %%
range_n_clusters = range(2, 11) 
inertias = []      
silhouettes = []   

for n in range_n_clusters:
    kmeans = KMeans(n_clusters=n, random_state=42)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_) 
    silhouettes.append(silhouette_score(X_scaled, kmeans.labels_))

# %%
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(range_n_clusters, inertias, 'o-', color='blue')
plt.title('Método do Cotovelo')
plt.xlabel('Número de Clusters (k)')
plt.ylabel('Inércia (Soma dos quadrados)')
plt.show()

# %%
plt.subplot(1,2,2)
plt.plot(range_n_clusters, silhouettes, 'o-', color='green')
plt.title('Coeficiente de Silhueta')
plt.xlabel('Número de Clusters (k)')
plt.ylabel('Silhouette Score')
plt.show()

# %%
k = 4
kmeans = KMeans(n_clusters=k, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

X_clustered = pd.DataFrame(X_scaled, columns=[f'feature_{i}' for i in range(X_scaled.shape[1])])
X_clustered['cluster'] = clusters

# reduzindo para 2 dimensoes 
pca = PCA(n_components=2)
pca_result = pca.fit_transform(X_scaled)

X_clustered['pca1'] = pca_result[:, 0]
X_clustered['pca2'] = pca_result[:, 1]

# conta quantos indivíduos tem por cluster
cluster_counts = X_clustered['cluster'].value_counts().sort_index()

plt.figure(figsize=(8,6))
for c in range(k):
    plt.scatter(
        X_clustered.loc[X_clustered['cluster'] == c, 'pca1'],
        X_clustered.loc[X_clustered['cluster'] == c, 'pca2'],
        label=f'Cluster {c} ({cluster_counts[c]} indivíduos)'
    )

centroids_pca = pca.transform(kmeans.cluster_centers_)

plt.scatter(
    centroids_pca[:, 0],
    centroids_pca[:, 1],
    s=200, c='black', marker='X', label='Centroides'
)

plt.title(f'Clusters (K={k})')
plt.xlabel('PCA 1')
plt.ylabel('PCA 2')
plt.legend(title="Clusters (n indivíduos)")
plt.show()