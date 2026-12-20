import numpy as np  # Import NumPy for numerical and matrix operations
import matplotlib.pyplot as plt  # Import Matplotlib for plotting results


class KMeansFromScratch:  # Define the K-Means clustering class from scratch
    def __init__(self, k=3, tol=1e-6, max_iter=300, random_state=42):  # Initialize hyperparameters
        self.k = k  # Set the number of clusters (k)
        self.tol = tol  # Set the convergence tolerance threshold (1e-6)
        self.max_iter = max_iter  # Set the maximum number of iterations allowed
        self.random_state = random_state  # Set random seed for reproducibility
        self.centroids = None  # Placeholder for cluster centroids
        self.labels = None  # Placeholder for assigned cluster labels
        self.n_iter_ = 0  # Counter for the number of iterations performed
        self.tss_ = None  # Placeholder for Total Sum of Squares (TSS)
        self.twcss_ = None  # Placeholder for Total Within-Cluster Sum of Squares (TWCSS)
        self.bcss_ = None  # Placeholder for Between-Cluster Sum of Squares (BCSS)
        self.pve_ = None  # Placeholder for Proportion of Variance Explained (PVE)

    def fit(self, X):  # Train the K-Means model on dataset X
        X = np.asarray(X, dtype=float)  # Convert input data to a float NumPy array
        n, p = X.shape  # Extract number of samples (n) and features (p)
        rng = np.random.default_rng(self.random_state)  # Create a random number generator

        # Initialize k centroids from a standard multivariate normal distribution MVN_p(0, I)
        self.centroids = rng.multivariate_normal(
            mean=np.zeros(p), cov=np.eye(p), size=self.k
        )

        for t in range(self.max_iter):  # Loop until max iterations or convergence
            # Compute Euclidean distances between every data point and every centroid
            distances = np.linalg.norm(
                X[:, np.newaxis, :] - self.centroids[np.newaxis, :, :], axis=2
            )
            labels = np.argmin(distances, axis=1)  # Assign each point to the closest centroid

            new_centroids = np.copy(self.centroids)  # Copy current centroids to store updates
            for c in range(self.k):  # Loop through each cluster index
                mask = labels == c  # Create a boolean mask for points in cluster c
                n_c = np.sum(mask)  # Count the number of points assigned to cluster c
                if n_c > 0:  # Check if the cluster is non-empty
                    new_centroids[c] = np.mean(X[mask], axis=0)  # Update centroid to the cluster mean
                else:  # Handle the case of an empty cluster
                    new_centroids[c] = X[rng.integers(0, n)]  # Reinitialize centroid to a random data point

            # Compute the maximum Euclidean shift among all centroids
            shift = np.max(np.linalg.norm(new_centroids - self.centroids, axis=1))
            self.centroids = new_centroids  # Update centroids with the newly computed positions
            self.labels = labels  # Save the current cluster assignments
            self.n_iter_ = t + 1  # Increment the iteration counter

            if shift <= self.tol:  # Check the stopping criterion
                break  # Stop the loop if centroids have converged

        self._compute_variance_metrics(X)  # Calculate TSS, TWCSS, BCSS, and PVE
        return self  # Return the fitted model instance

    def _compute_variance_metrics(self, X):  # Compute variance decomposition metrics
        x_bar = np.mean(X, axis=0)  # Calculate the global mean of the dataset
        self.tss_ = np.sum((X - x_bar) ** 2)  # Compute Total Sum of Squares (TSS)

        self.twcss_ = 0.0  # Initialize Total Within-Cluster Sum of Squares (TWCSS)
        for c in range(self.k):  # Loop through each cluster
            cluster_points = X[self.labels == c]  # Select points belonging to cluster c
            if len(cluster_points) > 0:  # Ensure cluster contains at least one point
                self.twcss_ += np.sum((cluster_points - self.centroids[c]) ** 2)  # Add cluster's squared distances

        self.bcss_ = self.tss_ - self.twcss_  # Compute Between-Cluster Sum of Squares (BCSS)
        self.pve_ = self.bcss_ / self.tss_ if self.tss_ > 0 else 0.0  # Compute Proportion of Variance Explained (PVE)

    def predict(self, X):  # Predict cluster labels for new data points
        X = np.asarray(X, dtype=float)  # Convert new data to a float NumPy array
        distances = np.linalg.norm(  # Compute Euclidean distances to the learned centroids
            X[:, np.newaxis, :] - self.centroids[np.newaxis, :, :], axis=2
        )
        return np.argmin(distances, axis=1)  # Return the index of the closest centroid for each point


if __name__ == "__main__":  # Run a demonstration if the script is executed directly
    rng = np.random.default_rng(0)  # Initialize a random generator for synthetic data
    cluster_1 = rng.normal(loc=[-3, -3], scale=0.8, size=(100, 2))  # Generate first 2D Gaussian cluster
    cluster_2 = rng.normal(loc=[3, 3], scale=0.8, size=(100, 2))  # Generate second 2D Gaussian cluster
    cluster_3 = rng.normal(loc=[-3, 3], scale=0.8, size=(100, 2))  # Generate third 2D Gaussian cluster
    X_sample = np.vstack([cluster_1, cluster_2, cluster_3])  # Stack all clusters into one dataset

    X_std = (X_sample - X_sample.mean(axis=0)) / X_sample.std(axis=0)  # Standardize features to mean 0 and variance 1

    model = KMeansFromScratch(k=3, tol=1e-6, random_state=42)  # Instantiate the K-Means model with k=3
    model.fit(X_std)  # Fit the model to the standardized dataset

    print(f"Converged in {model.n_iter_} iterations")  # Print the total number of iterations
    print(f"TSS   = {model.tss_:.4f}")  # Print the Total Sum of Squares
    print(f"TWCSS = {model.twcss_:.4f}")  # Print the Total Within-Cluster Sum of Squares
    print(f"BCSS  = {model.bcss_:.4f}")  # Print the Between-Cluster Sum of Squares
    print(f"PVE   = {model.pve_:.4f} ({model.pve_*100:.2f}% variance explained)")  # Print the PVE percentage

    plt.figure(figsize=(6, 5))  # Create a new figure of size 6x5 inches
    plt.scatter(X_std[:, 0], X_std[:, 1], c=model.labels, cmap="viridis", s=25, alpha=0.8)  # Plot data points colored by cluster
    plt.scatter(  # Plot the final centroids on top of the data
        model.centroids[:, 0],  # X-coordinates of centroids
        model.centroids[:, 1],  # Y-coordinates of centroids
        c="red",  # Set centroid marker color to red
        marker="X",  # Use an 'X' shape for centroids
        s=150,  # Set marker size
        label="Centroids",  # Add legend label
    )
    plt.title(f"K-Means from scratch (k=3, PVE={model.pve_*100:.1f}%)")  # Set the plot title with PVE
    plt.legend()  # Display the legend
    plt.tight_layout()  # Adjust subplot layout cleanly
    plt.savefig("kmeans_result.png", dpi=150)  # Save the plot as a PNG image
    plt.show()  # Display the plot window
