#%%
import pandas as pd

var = 'ut'

data = pd.read_excel('DataLab1_2025.xlsx', sheet_name='Data', index_col=0)

## shift the data by 1,2,3 period
#%%
import matplotlib.pyplot as plt

plt.hist(data['ut'], bins=30, edgecolor='black')
plt.title("Histogram of $u_t$")
plt.xlabel("$u_t$")
plt.ylabel("Frequency")
plt.show()
#%%

def rt(data):
    data['et_1'] = data['et'].shift(1)
    data['et_2'] = data['et'].shift(2)
    data['et_3'] = data['et'].shift(3)

    data.dropna(inplace=True)
    data[var] = 0.1 + data['et'] + 0.3*data['et_1'] - 0.2*data['et_2'] + 0.1*data['et_3']

if var=='rt': rt(data) 
print(data.head())
    
# %%

import numpy as np
from scipy.stats import norm, chi2

def solution_a():
    T = len(data[var])
    rt_skew = data[var].skew()
    rt_kurt = data[var].kurtosis()


    Z_skew = np.sqrt(T/6) * rt_skew
    Z_kurt = np.sqrt(T/24) * rt_kurt
    print(f"Z_skew: {Z_skew:.3f}, Z_kurt: {Z_kurt:.3f}")

    BJ = T/6 * (rt_skew**2) + T/24 * (rt_kurt**2)
    print(f"Bowman and Shenton test statistic (BJ): {BJ:.3f}")
    
    # P-values
    p_skew = 2 * (1 - norm.cdf(abs(Z_skew)))
    p_kurt = 2 * (1 - norm.cdf(abs(Z_kurt)))
    p_BJ = 1 - chi2.cdf(BJ, df=2)

    print(f"P-value for skewness test: {p_skew:.5f}")
    print(f"P-value for kurtosis test: {p_kurt:.5f}")
    print(f"P-value for Bowman and Shenton test: {p_BJ:.5f}")
    
solution_a()


#%%

import matplotlib.pyplot as plt

def solution_b(data):
    for i in range(1,6):
        data[f'{var}_{i}'] = data[var].shift(i)

    data.dropna(inplace=True)
    T = len(data[var])
    rho = []
    for i in range(1,6):
        corr = data[var].corr(data[f'{var}_{i}'])

        Z = corr * np.sqrt(T)
        p = 2 * (1 - norm.cdf(abs(Z)))
        print(f"Lag {i}: rho = {corr:.5f}, Z = {Z:.5f}, p-value = {p:.5f}")
        rho.append(corr)

    
    Qm = 0
    for k in range(1,6):
        Qm += rho[k-1]**2 / (T - k)
    Qm *= T * (T + 2)
    
    p_value_Qm = 1-chi2.cdf(Qm, df=5)
    
    print(f"Box-Pierce Qm statistic: {Qm:.3f}")
    print(f"P-value for Box-Pierce test: {p_value_Qm:.3f}")
    
    rho_intervals = [(rho[i] -1.96/np.sqrt(T), rho[i] + 1.96/np.sqrt(T)) for i in range(5)]

    plt.plot(range(1,6), rho, marker='o')
    plt.fill_between(range(1,6), [x[0] for x in rho_intervals], [x[1] for x in rho_intervals], color='b', alpha=0.1)
    plt.title("Autocorrelation with 95% Confidence Intervals")
    plt.xlabel("Lag")
    plt.ylabel("Autocorrelation")
    plt.xticks(range(1,6))
    plt.xlim(1, 5)
    plt.show()

solution_b(data)
# %%
## c)
import statsmodels.api as sm

def solution_c(data):
    X = data[[f'{var}_{i}' for i in range(1,6)]]
    X = sm.add_constant(X)
    y = data[var]

    model = sm.OLS(y, X).fit()
    print(model.summary())
    pacf = model.params[1:]   # skip constant
    print("PACF estimates:")
    print(pacf)

solution_c(data)

# %%
def solution_d(data):

    # MA(3) parameters
    theta1 = 0.3
    theta2 = -0.2
    theta3 = 0.1

    den = 1 + theta1**2 + theta2**2 + theta3**2

    rho1 = (theta1 + theta1*theta2 + theta2*theta3) / den
    rho2 = (theta2 + theta1*theta3) / den
    rho3 = theta3 / den

    print("rho1 =", f'{rho1:.3f}')
    print("rho2 =", f'{rho2:.3f}')
    print("rho3 =", f'{rho3:.3f}')

solution_d(data)
# %%

def solution_e(data):
    q = 5
    rt = data[var]

    # Overlapping q-period returns: sum over rolling window of length q
    rt_q = rt.rolling(window=q).sum().dropna()
    
    sigma_a2 = np.var(rt, ddof=1)
    sigma_c2 = (1/q) * np.var(rt_q, ddof=1)
    
    mu_r = sigma_c2 / sigma_a2 - 1
    
    var_mu_r = 2 * (2*q - 1) * (q - 1) / (3*q * len(rt))

    # Standardized test statistic
    Z = mu_r / np.sqrt(var_mu_r)
    p_value = 2 * (1 - norm.cdf(abs(Z)))

    print(f"Variance Ratio: {(mu_r + 1):.3f}")
    print(f"Test statistic Z: {Z:.3f}")
    print(f"p-value: {p_value:.3f}")

solution_e(data)
# %%
