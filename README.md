# Fixed Income Portfolio Risk Engine

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A comprehensive fixed income portfolio risk management system featuring yield curve modeling, bond pricing, duration/convexity analytics, Value at Risk (VaR), and stress testing.

![Stress Test Results](outputs/stress_test.png)

## 🎯 Project Overview

This engine provides institutional-grade risk analytics for fixed income portfolios:

- **Yield Curve Modeling**: Nelson-Siegel-Svensson (NSS) model with interpolation
- **Bond Pricing**: Treasury, Corporate, Callable bonds with full analytics
- **Duration Analytics**: Macaulay, Modified, Effective, and Key Rate Durations
- **VaR Calculation**: Historical, Parametric, and Monte Carlo methods
- **Expected Shortfall**: Conditional VaR (CVaR) for tail risk
- **Stress Testing**: 15+ predefined scenarios including historical crises

## 📊 Features

### Yield Curve Module
| Feature | Description |
|---------|-------------|
| NSS Model | 6-parameter Nelson-Siegel-Svensson fitting |
| Interpolation | Smooth rate interpolation for any maturity |
| Forward Rates | Implied forward rate calculation |
| Discount Factors | Zero-coupon discount factor derivation |

### Bond Pricing
| Bond Type | Features |
|-----------|----------|
| Treasury | Zero-coupon and coupon bonds |
| Corporate | Credit spread adjustment |
| Callable | Call price and date modeling |
| FRN | Floating rate note support |

### Risk Metrics
| Metric | Methods |
|--------|---------|
| VaR | Historical, Parametric (Var-Cov), Monte Carlo |
| Expected Shortfall | Tail risk beyond VaR |
| Duration | Macaulay, Modified, Effective, Key Rate |
| Convexity | Standard and effective convexity |
| DV01 | Dollar value of 1 basis point |

### Stress Scenarios
| Scenario | Yield Change |
|----------|--------------|
| Parallel +100bp | +100 bp |
| Parallel +200bp | +200 bp |
| 2008 Financial Crisis | +150 bp |
| 2020 COVID Shock | -125 bp |
| 2022 Rate Hike | +250 bp |
| Stagflation | +300 bp |
| Deflation | -200 bp |
| Curve Steepening | +100 bp |
| Curve Flattening | -50 bp |
| Credit Spread Widening | +75 bp |
| Flight to Quality | -100 bp |

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/fixed-income-risk-engine.git
cd fixed-income-risk-engine

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Run the Engine

```bash
python main.py
```

### Expected Output

```
======================================================================
  FIXED INCOME PORTFOLIO RISK ENGINE
  Run Date: 2024-12-29 10:30:00
======================================================================

----------------------------------------------------------------------
  1. YIELD CURVE CONSTRUCTION
----------------------------------------------------------------------

Treasury Yields (Input):
   0.25Y:  5.250%
   0.50Y:  5.100%
   1.00Y:  4.800%
   ...

NSS Model Parameters:
  beta0:   0.043521
  beta1:   0.009234
  beta2:  -0.021456
  ...

----------------------------------------------------------------------
  4. VALUE AT RISK ANALYSIS
----------------------------------------------------------------------

1-Day VaR (99% Confidence):
--------------------------------------------------
  Historical      VaR: $    3,245.67 (0.58%)  ES: $    4,123.45
  Parametric      VaR: $    3,456.78 (0.62%)  ES: $    4,234.56
  Monte Carlo     VaR: $    3,389.12 (0.61%)  ES: $    4,189.23
```

## 📁 Project Structure

```
fixed-income-risk-engine/
├── main.py              # Main entry point
├── yield_curve.py       # Yield curve modeling (NSS)
├── bond_pricing.py      # Bond valuation & analytics
├── risk_metrics.py      # VaR, ES, stress testing
├── requirements.txt     # Python dependencies
├── README.md           # This file
├── LICENSE             # MIT License
└── outputs/            # Generated reports & charts
    ├── yield_curve.png
    ├── portfolio_holdings.csv
    ├── var_analysis.csv
    ├── var_comparison.png
    ├── stress_test_results.csv
    └── stress_test.png
```

## 🔧 Usage Examples

### Build a Custom Yield Curve

```python
from yield_curve import YieldCurve

# Create yield curve from market data
yc = YieldCurve()
yc.load_from_dict({
    0.25: 0.0525,  # 3-month: 5.25%
    1.0: 0.0480,   # 1-year: 4.80%
    5.0: 0.0420,   # 5-year: 4.20%
    10.0: 0.0435,  # 10-year: 4.35%
    30.0: 0.0450   # 30-year: 4.50%
})

# Fit NSS model
params = yc.fit_nss()

# Get interpolated rate for any maturity
rate_7y = yc.get_rate(7.0)
print(f"7-Year Rate: {rate_7y*100:.3f}%")
```

### Price a Bond

```python
from bond_pricing import Bond, BondPricer, BondType
from yield_curve import YieldCurve, get_sample_treasury_curve

# Setup yield curve
yc = YieldCurve()
yc.load_from_dict(get_sample_treasury_curve())
yc.fit_nss()

# Create pricer
pricer = BondPricer(yc)

# Create a corporate bond
bond = Bond(
    name="Corporate 5Y",
    face_value=100000,
    coupon_rate=0.055,      # 5.5% coupon
    maturity=5.0,
    frequency=2,            # Semi-annual
    bond_type=BondType.CORPORATE,
    credit_spread=0.015     # 150bp spread
)

# Get full analytics
analytics = pricer.get_analytics(bond)
print(f"Price: ${analytics['price']:,.2f}")
print(f"YTM: {analytics['yield_to_maturity']:.2f}%")
print(f"Duration: {analytics['modified_duration']:.2f} years")
print(f"DV01: ${analytics['dv01']:.2f}")
```

### Calculate Portfolio VaR

```python
from risk_metrics import RiskMetrics
from bond_pricing import create_sample_portfolio

# Create portfolio and risk engine
portfolio = create_sample_portfolio()
risk_engine = RiskMetrics(yc, pricer)
risk_engine.load_historical_yields()

# Calculate VaR (99% confidence, 1-day)
var_result = risk_engine.monte_carlo_var(
    portfolio, 
    confidence=0.99, 
    holding_period=1,
    n_simulations=10000
)

print(f"1-Day 99% VaR: ${var_result.var_amount:,.2f}")
print(f"Expected Shortfall: ${var_result.expected_shortfall:,.2f}")
```

### Run Stress Tests

```python
# Predefined scenarios
stress_results = risk_engine.stress_test(portfolio)
print(stress_results)

# Custom scenarios
custom_scenarios = {
    'Mild Tightening': 25,
    'Aggressive Hike': 150,
    'Emergency Cut': -75
}
custom_results = risk_engine.stress_test(portfolio, custom_scenarios)
```

## 🔬 Methodology

### Nelson-Siegel-Svensson Model

The NSS model expresses the yield curve as:

```
y(t) = β₀ + β₁[(1-e^(-t/τ₁))/(t/τ₁)] 
         + β₂[(1-e^(-t/τ₁))/(t/τ₁) - e^(-t/τ₁)]
         + β₃[(1-e^(-t/τ₂))/(t/τ₂) - e^(-t/τ₂)]
```

Where:
- β₀: Long-term rate level
- β₁: Short-term component (slope)
- β₂: Medium-term component (curvature)
- β₃: Second curvature (Svensson extension)
- τ₁, τ₂: Decay factors

### Value at Risk Methods

| Method | Approach | Pros | Cons |
|--------|----------|------|------|
| **Historical** | Uses actual past returns | No distribution assumptions | Limited by history |
| **Parametric** | Assumes normal distribution | Fast, analytical | Underestimates tails |
| **Monte Carlo** | Simulates thousands of scenarios | Flexible, handles non-linearity | Computationally intensive |

### Duration-Convexity Approximation

Price change estimation:

```
ΔP/P ≈ -Duration × Δy + 0.5 × Convexity × (Δy)²
```

## 📚 References

- Diebold, F.X. & Li, C. (2006). "Forecasting the Term Structure of Government Bond Yields"
- Hull, J.C. (2018). "Options, Futures, and Other Derivatives"
- Fabozzi, F.J. (2007). "Fixed Income Analysis"
- Basel Committee - "Fundamental Review of the Trading Book" (FRTB)

## 🛠️ Future Enhancements

- [ ] Key rate duration with full curve bumping
- [ ] Credit spread term structure
- [ ] OAS calculation for callable bonds
- [ ] FRTB-compliant reporting
- [ ] Real-time market data integration
- [ ] Web dashboard interface

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

**Aditya Sakhale**
- GitHub: [@Aditya-00a](https://github.com/Aditya-00a)
- LinkedIn: [Aditya Sakhale](https://www.linkedin.com/in/adityasakhale/)

---

⭐ If you found this project helpful, please consider giving it a star!
