import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import euclidean_distances
import time

search_id = 36566
ch = 1

calcMethod = 'euclidian_distance'
# calcMethod = 'dot_product'

# # Load CSV file into pandas DataFrame
df = pd.read_csv(f'~/Desktop/anomalyResults/outResults/realTime/Data/visualFeatures_Ch_{ch}.csv')

print(f'num of rows = {len(df)}')

if calcMethod == 'euclidian_distance':

    df2 = pd.read_csv(f'~/Desktop/anomalyResults/outResults/realTime/Data/classificationTrainEvents_Ch_{ch}.csv')
    df = pd.merge(df, df2[['Object ID', 'sqrt_area', 'aspectRatio']], on='Object ID', how='left')
    # 'cX', 'cY'

    # print(df.head())

    # Select columns excluding the first column (object IDs)
    cols_to_include = df.columns[1:]
    df_selected = df[cols_to_include].astype(float)

    start = time.time()
    _ = euclidean_distances(df_selected.values, df_selected[df['Object ID'] == search_id].values)
    end = time.time()
    print(f'ReID calc time - {round((end - start) * 1000, 1)}msec')
    print()

    start = time.time()

    # Calculate Euclidean distance matrix
    dist_matrix = euclidean_distances(df_selected.values, df_selected.values)

    # Find the index of object ID search_id in the DataFrame
    index_search_id = df.index[df['Object ID'] == search_id].tolist()[0]

    # Get the Euclidean distances for object ID search_id with other object IDs
    euclidean_distances_search_id = dist_matrix[index_search_id]

    # Sort the Euclidean distances in ascending order (least similar to most similar)
    sorted_indices = euclidean_distances_search_id.argsort()

    end = time.time()

    print(f'Full df Calc time - {round((end - start) * 1000, 1)}msec')
    print()

    # Print the top ten object IDs with the least Euclidean distance (most different from search_id)
    print("Top object IDs with least Euclidean distance from search_id:")
    for idx in sorted_indices[:10]:
        print(
            f"Object ID: {df.iloc[idx]['Object ID']:.0f}, Euclidean Distance: {euclidean_distances_search_id[idx]:.0f}")

    print()

    # Find the lowest distance pairs
    # Set the diagonal to np.inf to exclude self-pairs
    np.fill_diagonal(dist_matrix, np.inf)

    # Extract the upper triangular part of the distance matrix
    upper_tri_indices = np.triu_indices_from(dist_matrix, k=1)
    upper_tri_values = dist_matrix[upper_tri_indices]

    # Find the indices of the 10 smallest distances in the upper triangular part
    smallest_indices = np.argsort(upper_tri_values)[:10]

    # Map these indices back to the corresponding object IDs
    object_pairs = [(df.iloc[upper_tri_indices[0][idx]]['Object ID'], df.iloc[upper_tri_indices[1][idx]]['Object ID'])
                    for idx in smallest_indices]

    # Print the 10 pairs with the lowest Euclidean distances
    print("Top pairs of object IDs with the lowest Euclidean distance:")
    for idx in smallest_indices:
        obj_id_1 = df.iloc[upper_tri_indices[0][idx]]['Object ID']
        obj_id_2 = df.iloc[upper_tri_indices[1][idx]]['Object ID']
        distance = upper_tri_values[idx]
        print(f"Object ID {obj_id_1:.0f}, Object ID {obj_id_2:.0f}, Euclidean Distance: {distance:.0f}")

    model = iso.iForest(ntrees=100, sample=256, exlevel=(len(cols_to_include) - 1))
    model.fit(np.array(df_selected))
    scores = model.compute_paths(np.array(df_selected))

    top_indices = np.argsort(scores)[-10:][::-1]

    # Print the top ten object IDs with the highest scores
    print()
    print("Top object IDs with the highest scores:")
    for idx in top_indices:
        obj_id = df.iloc[idx]['Object ID']
        score = scores[idx]
        print(f"Object ID: {obj_id:.0f}, Score: {score:.2f}")


elif calcMethod == 'dot_product':

    # dot product method - faster but cannot add features of size and aspect ratio because of the scaling

    # Select columns excluding the first column (object IDs)
    cols_to_include = df.columns[1:]
    df_selected = df[cols_to_include].astype(float)

    start = time.time()
    row_norms = np.linalg.norm(df_selected.values, axis=1, keepdims=True)
    df_normalized = df_selected.div(row_norms, axis=0)
    _ = np.dot(df_selected, df_selected[df['Object ID'] == search_id].T)
    end = time.time()
    print(f'ReID calc time - {round((end - start) * 1000, 1)}msec')
    print()

    start = time.time()

    # L2 Normalization per row
    row_norms = np.linalg.norm(df_selected.values, axis=1, keepdims=True)
    df_normalized = df_selected.div(row_norms, axis=0)

    # Perform dot product of the normalized matrix and its transpose
    dot_product_matrix = np.dot(df_normalized, df_normalized.T)

    # Find the index of object ID search_id in the DataFrame
    index_search_id = df.index[df['Object ID'] == search_id].tolist()[0]

    # Get the dot product values for object ID search_id with other object IDs
    dot_product_values = dot_product_matrix[index_search_id]

    # Sort the dot product values in descending order and get the top ten object IDs
    top_ten_ids = dot_product_values.argsort()[:-11:-1]

    end = time.time()

    print(f'Calc time - {round((end - start) * 1000, 1)}msec')
    print()

    # Print the top ten object IDs with the highest dot product with search_id
    print("Top ten object IDs with highest dot product with search_id:")
    for id in top_ten_ids:
        print(f"Object ID: {df.iloc[id]['Object ID']}, Dot Product: {dot_product_values[id]}")
