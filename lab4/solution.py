#%%

import pandas as pd
import numpy as np

df = pd.read_excel('DataLab4_2025.xlsx')

#%%
# Swedish month mapping
swedish_months = {
    "januari": 1, "februari": 2, "mars": 3, "april": 4,
    "maj": 5, "juni": 6, "juli": 7, "augusti": 8,
    "september": 9, "oktober": 10, "november": 11, "december": 12
}

# Convert strings to datetime
def parse_swedish_date(s):
    year, month_name = s.split()
    month = swedish_months[month_name.lower()]
    return pd.Timestamp(year=int(year), month=month, day=1)


date_col = df.columns[0] 
dates = df[date_col].apply(parse_swedish_date)
print(dates)

# %%
print(df.head())
# %%
rate_cols = ['1Y %', '2Y %', '5Y %', '7Y %', '10Y %']
inflation = ['Inflation Sweden %']

# %%
R = df[rate_cols].to_numpy()          # T x N matrix of interest rates
inflation = df[inflation].to_numpy()  # T x 1 vector of inflation rates


# %%
cov_matrix = np.cov(R, rowvar=False)

# %%
# Eigen decomposition
eigvals, eigvecs = np.linalg.eig(cov_matrix)

# Sort eigenvalues descending
idx = np.argsort(eigvals)[::-1]
eigvals = eigvals[idx]
eigvecs = eigvecs[:, idx]   # columns are eigenvectors

# First three principal component weight vectors x1, x2, x3
x1 = eigvecs[:, 0]
x2 = eigvecs[:, 1]
x3 = eigvecs[:, 2]

# Corresponding principal component time series (scores)
PC1 = R @ x1
PC2 = R @ x2
PC3 = R @ x3

#%%
maturities = [1, 2, 5, 7, 10]

plt.figure()
plt.plot(maturities, x1, marker='o', label='PC1', color='r')
plt.plot(maturities, x2, marker='o', label='PC2', color='black')
plt.plot(maturities, x3, marker='o', label='PC3', color='blue')
plt.xlabel("Maturity")
plt.ylabel("Loading")
plt.xticks(maturities)
plt.legend()
plt.grid(True)
plt.title("Loadings of x1,x2,x3 components")
plt.show()


# %%
# Add date index if available
import matplotlib.pyplot as plt

# PC1 and inflation
plt.figure()
plt.plot(dates, PC1, label='PC1')
plt.plot(dates, inflation, label='Inflation')
plt.xlabel("Time")
plt.title("PC1 and inflation")
plt.legend()
plt.grid(True)
plt.show()

# PC2 and inflation
plt.figure()
plt.plot(dates, PC2, label='PC2')
plt.plot(dates, inflation, label='Inflation')
plt.xlabel("Time")
plt.title("PC2 and inflation")
plt.legend()
plt.grid(True)
plt.show()
# %%
corr_pc1 = np.corrcoef(PC1, inflation[:, 0])[0, 1]
corr_pc2 = np.corrcoef(PC2, inflation[:, 0])[0, 1]

print("Correlation PC1 - Inflation:", corr_pc1)
print("Correlation PC2 - Inflation:", corr_pc2)
# %%
