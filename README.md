# Option Pricing with Neural Networks

**Can a neural network replace an expensive pricing calculation, and how far can it be trusted?**

This project trains neural networks on synthetic option prices and compares them with exact Black-Scholes values and Monte Carlo. It covers European calls, Greeks, implied volatility, Asian options, SHAP and a physics-informed network (PINN).

🇬🇧 [English notebook](Neural_Network_Pricing_english.ipynb) · 🇫🇷 [Notebook français](Pricing_Réseaux_Neurones_français.ipynb)

*The notebooks focus on the method, the results and their interpretation. The calculation code is not included.*

## Key Results

European calls, 500 options compared with the exact Black-Scholes price:

| Method | RMSE (€) | Mean relative error |
|---|---|---|
| Neural network | 0.169 | 1.6% |
| Monte Carlo, 1,000 paths | 0.842 | 4.2% |
| Monte Carlo, 100,000 paths | 0.088 | 0.4% |

On the 30,000-option test set, $R^2=0.9997$ and the RMSE on $C/S$ is 0.0023.

**Main takeaway:** accurate prices do not guarantee accurate Greeks. Delta is satisfactory, but Gamma is not usable for hedging.

![Greeks of the network compared with Black-Scholes](images/04_greeks.png)

## Methodology

1. 200,000 synthetic calls, with inputs reduced to four variables by homogeneity
2. Residual network (548,737 parameters) with early stopping
3. Delta and Vega by automatic differentiation, Gamma by finite differences
4. Volatility surface learned from noisy simulated points
5. Asian options trained on 10,000 Monte Carlo prices
6. SHAP interpretation
7. PINN based on the Black-Scholes equation

## Limitations

- All data are synthetic, with no real market prices.
- Relative errors are very large for deep out-of-the-money options.
- The PINN has not converged (mean absolute error of €2.17).
- Absence of arbitrage is not enforced on the volatility surface.

## Skills Demonstrated

Derivatives pricing · Deep learning with PyTorch · Automatic differentiation · Monte Carlo · Volatility surface · Model interpretability · Model validation

## Technologies

Python · PyTorch · NumPy · Pandas · SciPy · scikit-learn · SHAP · Matplotlib

## Résumé en français

Des réseaux de neurones sont entraînés sur des prix d'options synthétiques, puis comparés à Black-Scholes et à Monte-Carlo. Le réseau atteint une RMSE de 0,17 € sur les calls européens et suit bien les prix d'options asiatiques. L'étude montre aussi ses limites : un Gamma inexploitable, de fortes erreurs relatives très en dehors de la monnaie et un PINN encore non convergé.

## Author

**Souleymane Diabate**

MSc Probability and Finance (El Karoui)

Sorbonne Université
