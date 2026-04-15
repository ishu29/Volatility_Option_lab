import numpy as np
from scipy.stats import norm

def d1(S,K,r,sigma,T):
  return (np.log(S/K) + (r + 0.5 * sigma**2) * T)/ sigma * np.sqrt(T)

def d2(S,K,r,sigma,T):
  return d1(S,K,r,sigma,T) - sigma * np.sqrt(T)

def call_price(S,K,r,sigma,T):
  D1 = d1(S,K,r,sigma,T)
  D2 = d2(S,K,r,sigma,T)

  return S * norm.cdf(D1) - K * np.exp(-r * T) * norm.cdf(D2)

def put_price(S,K,r,sigma,T):
  D1 = d1(S,K,r,sigma,T)
  D2 = d2(S,K,r,sigma,T)

  return K * np.exp(-r * T) * norm.cdf(-D2)- S * norm.cdf(-D1) 

def delta(S,K,r,sigma,T, option_type = "call"):
  D1 = d1(S,K,r,sigma,T)
  if option_type == "call":
    return norm.cdf(D1)
  else:
    return norm.cdf(D1) - 1
  
def gamma(S,K,r,sigma,T):
  D1 = d1(S,K,r,sigma,T)
  return norm.pdf(D1) / (S * sigma * np.sqrt(T))

def vega(S,K,r,sigma,T):
  D1 = d1(S,K,r,sigma,T)
  return S * norm.pdf(D1) * np.sqrt(T)

def theta(S,K,r,sigma,T, option_type = "call") :
  D1 = d1(S,K,r,sigma,T)
  D2 = d2(S,K,r,sigma,T)

  term1 = -(S * norm.pdf(D1) * sigma)/2 * np.sqrt(T)

  if option_type == "call":
    term2 = -r * K * np.exp(-r*T) * norm.cdf(D2)
    return term1 + term2
  
  else:
    term2 = r * K * np.exp(-r*T) * norm.cdf(D2)
    return term1 + term2
  
def implied_vol(price, S, K, r, T,
                option_type="call",
                initial_guess=0.2,
                tol=1e-6,
                max_iter=10000):

    sigma = initial_guess
    for i in range(max_iter):
        if option_type == "call":
            model_price = call_price(S, K, r, sigma, T)
        else:
            model_price = put_price(S, K, r, sigma, T)
        error = model_price - price
# convergence check
        if abs(error) < tol:
            return sigma
        v = vega(S, K, r, sigma, T)
        if v < 1e-8:
            break
        sigma = sigma - error / v
# if not converged
    return np.nan