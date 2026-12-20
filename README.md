# K-Means Clustering from Scratch

Python (NumPy) implementation of the **K-Means** clustering algorithm built from scratch, without using external clustering libraries.

## Mathematical Formulation
- **Initialization**: $\hat{\mu}_c^{(0)} \sim \mathcal{N}_p(0, I)$
- **Label Assignment**: $\hat{z}_i^{(t+1)} = \arg\min_{c=1,\dots,k} \|x_i - \hat{\mu}_c^{(t)}\|_2$
- **Centroid Update**: $\hat{\mu}_c^{(t+1)} = \frac{1}{\hat{n}_c^{(t+1)}} \sum_{i=1}^n \mathbb{I}(\hat{z}_i^{(t+1)} = c) x_i$
- **Stopping Criterion**: $\max_c \|\hat{\mu}_c^{(t+1)} - \hat{\mu}_c^{(t)}\|_2 \le 10^{-6}$
- **Evaluation**: Variance decomposition $\text{TSS} = \text{TWCSS} + \text{BCSS}$ and Proportion of Variance Explained $\text{PVE} = \frac{\text{BCSS}}{\text{TSS}} = 1 - \frac{\text{TWCSS}}{\text{TSS}}$.

## Usage
```bash
python kmeans.py
```
