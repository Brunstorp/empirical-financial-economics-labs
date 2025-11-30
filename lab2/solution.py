#%%
import pandas as pd

data = pd.read_excel('DataLab2_2025.xlsx',index_col=0,parse_dates=True)

import numpy as np
# Create log returns
returns = np.log(data).diff().values.flatten()
returns[0] = 0
T = len(returns)

print(data.head())

print(returns)

#initial values
mu=0
omega=0.001
alpha = 0.1
beta = 0.1
gamma = 0.1

initial_params = [mu, omega, alpha, beta, gamma]

models = ['ARCH(1)', 'GARCH(1,1)', 'TGARCH(1,1)']
   
#%%

initial_variance = returns.var(ddof=1)

def model_variance(model_name, params, eta):
    
    mu, omega, alpha, beta, gamma = params
    
    sigma2 = np.zeros(T)
    sigma2[0] = initial_variance

    for t in range(1, T):
        eta_sq = eta[t-1]**2
        
        indicator = 1 if eta[t-1] < 0 else 0
        
        if model_name == 'ARCH(1)':
            sigma2[t] = omega + alpha * eta_sq
            
        elif model_name == 'GARCH(1,1)':
            sigma2[t] = omega + alpha * eta_sq + beta * sigma2[t-1]
            
        elif model_name == 'TGARCH(1,1)':
            sigma2[t] = omega + alpha * eta_sq + gamma * eta_sq * indicator + beta * sigma2[t-1]
        else:
            raise ValueError(f"Unknown model name: {model_name}")
        
        if sigma2[t] <= 0:
            sigma2[t] = 1e-6  # Prevent non-positive variance
    
    return sigma2

     
#%%
from scipy.optimize import minimize

def objective(params, model_name):
        eta = returns - params[0]
        sigma2 = model_variance(model_name, params, eta)
        LL = -0.5 * np.log(sigma2) - (eta)**2 / (2*sigma2)
        return -np.sum(LL)       # NEGATIVE because we minimize

def optimize_model(model_name, initial_params):
    
    bounds = [(-1,1), (0, None), (0,None), (0, None), (0,None)]
        
    result = minimize(objective, initial_params, args=(model_name,), bounds=bounds)
    return result

optimized_parameters = {
    'ARCH(1)': None,
    'GARCH(1,1)': None,
    'TGARCH(1,1)': None
}

for model_name in models:
    result = optimize_model(model_name, initial_params)
    optimized_parameters[model_name] = result.x
    print(f"Optimized parameters for {model_name}: {result.x}")
    print(f'Log-Likelihood: {-result.fun}')
    
    
#%%
dates = data.index

import matplotlib.pyplot as plt

for model_name in models:
    params = optimized_parameters[model_name]
    eta = returns - params[0]
    sigma2 = model_variance(model_name, params, eta)
    
    plt.figure(figsize=(12,6))
    plt.plot(dates, np.sqrt(sigma2), label=f'{model_name} Estimated Volatility')
    plt.title(f'Estimated Volatility using {model_name}')
    plt.xlabel('Date')
    plt.ylabel('Volatility')
    plt.show()
xw
# %%
