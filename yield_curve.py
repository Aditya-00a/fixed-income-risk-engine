"""
Yield Curve Module
==================
Nelson-Siegel-Svensson yield curve modeling and interpolation.

Author: Aditya Sakhale
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from dataclasses import dataclass
from typing import List, Tuple, Optional
import matplotlib.pyplot as plt


@dataclass
class YieldCurvePoint:
    """Single point on the yield curve."""
    maturity: float  # in years
    rate: float      # as decimal (0.05 = 5%)


class NelsonSiegelSvensson:
    """
    Nelson-Siegel-Svensson (NSS) yield curve model.
    
    The NSS model extends Nelson-Siegel with an additional curvature term:
    
    y(t) = β0 + β1 * [(1 - exp(-t/τ1)) / (t/τ1)]
             + β2 * [(1 - exp(-t/τ1)) / (t/τ1) - exp(-t/τ1)]
             + β3 * [(1 - exp(-t/τ2)) / (t/τ2) - exp(-t/τ2)]
    
    Parameters:
    - β0: Long-term rate level
    - β1: Short-term component (slope)
    - β2: Medium-term component (curvature 1)
    - β3: Second curvature component
    - τ1, τ2: Decay factors
    """
    
    def __init__(self):
        self.params = None
        self.fitted = False
        
    def _nss_rate(self, t: float, beta0: float, beta1: float, 
                  beta2: float, beta3: float, tau1: float, tau2: float) -> float:
        """Calculate NSS rate for a given maturity."""
        if t <= 0:
            return beta0 + beta1
        
        # Nelson-Siegel components
        exp_tau1 = np.exp(-t / tau1)
        factor1 = (1 - exp_tau1) / (t / tau1)
        factor2 = factor1 - exp_tau1
        
        # Svensson extension
        exp_tau2 = np.exp(-t / tau2)
        factor3 = (1 - exp_tau2) / (t / tau2) - exp_tau2
        
        return beta0 + beta1 * factor1 + beta2 * factor2 + beta3 * factor3
    
    def _objective(self, params: np.ndarray, maturities: np.ndarray, 
                   rates: np.ndarray) -> float:
        """Sum of squared errors objective function."""
        beta0, beta1, beta2, beta3, tau1, tau2 = params
        
        # Ensure tau values are positive
        if tau1 <= 0 or tau2 <= 0:
            return 1e10
        
        fitted_rates = np.array([
            self._nss_rate(t, beta0, beta1, beta2, beta3, tau1, tau2) 
            for t in maturities
        ])
        
        return np.sum((rates - fitted_rates) ** 2)
    
    def fit(self, maturities: np.ndarray, rates: np.ndarray) -> dict:
        """
        Fit the NSS model to observed yield curve data.
        
        Parameters:
        -----------
        maturities : array-like
            Maturities in years
        rates : array-like
            Observed rates (as decimals)
            
        Returns:
        --------
        dict : Fitted parameters
        """
        maturities = np.array(maturities)
        rates = np.array(rates)
        
        # Initial parameter guesses
        initial_params = [
            rates[-1],           # beta0: long-term rate
            rates[0] - rates[-1], # beta1: slope
            0.0,                  # beta2: curvature 1
            0.0,                  # beta3: curvature 2
            1.0,                  # tau1
            5.0                   # tau2
        ]
        
        # Bounds for parameters
        bounds = [
            (-0.1, 0.2),   # beta0
            (-0.2, 0.2),   # beta1
            (-0.3, 0.3),   # beta2
            (-0.3, 0.3),   # beta3
            (0.1, 10.0),   # tau1
            (0.1, 30.0)    # tau2
        ]
        
        # Optimize
        result = minimize(
            self._objective,
            initial_params,
            args=(maturities, rates),
            method='L-BFGS-B',
            bounds=bounds
        )
        
        self.params = {
            'beta0': result.x[0],
            'beta1': result.x[1],
            'beta2': result.x[2],
            'beta3': result.x[3],
            'tau1': result.x[4],
            'tau2': result.x[5]
        }
        self.fitted = True
        
        return self.params
    
    def get_rate(self, maturity: float) -> float:
        """Get interpolated rate for any maturity."""
        if not self.fitted:
            raise ValueError("Model must be fitted first")
        
        return self._nss_rate(
            maturity,
            self.params['beta0'],
            self.params['beta1'],
            self.params['beta2'],
            self.params['beta3'],
            self.params['tau1'],
            self.params['tau2']
        )
    
    def get_curve(self, maturities: np.ndarray) -> np.ndarray:
        """Get rates for multiple maturities."""
        return np.array([self.get_rate(t) for t in maturities])
    
    def get_forward_rate(self, t1: float, t2: float) -> float:
        """
        Calculate forward rate between t1 and t2.
        
        f(t1, t2) = [r(t2) * t2 - r(t1) * t1] / (t2 - t1)
        """
        if t2 <= t1:
            raise ValueError("t2 must be greater than t1")
        
        r1 = self.get_rate(t1)
        r2 = self.get_rate(t2)
        
        return (r2 * t2 - r1 * t1) / (t2 - t1)
    
    def get_discount_factor(self, maturity: float) -> float:
        """Calculate discount factor for a given maturity."""
        rate = self.get_rate(maturity)
        return np.exp(-rate * maturity)


class YieldCurve:
    """
    Yield curve manager with multiple interpolation methods.
    """
    
    def __init__(self):
        self.data = []
        self.nss_model = NelsonSiegelSvensson()
        
    def add_point(self, maturity: float, rate: float):
        """Add a yield curve point."""
        self.data.append(YieldCurvePoint(maturity, rate))
        self.data.sort(key=lambda x: x.maturity)
        
    def load_from_dict(self, data: dict):
        """Load yield curve from dictionary {maturity: rate}."""
        self.data = []
        for maturity, rate in data.items():
            self.add_point(float(maturity), float(rate))
    
    def fit_nss(self) -> dict:
        """Fit Nelson-Siegel-Svensson model to the data."""
        maturities = np.array([p.maturity for p in self.data])
        rates = np.array([p.rate for p in self.data])
        return self.nss_model.fit(maturities, rates)
    
    def get_rate(self, maturity: float, method: str = 'nss') -> float:
        """
        Get interpolated rate.
        
        Methods:
        - 'nss': Nelson-Siegel-Svensson (default)
        - 'linear': Linear interpolation
        """
        if method == 'nss':
            return self.nss_model.get_rate(maturity)
        elif method == 'linear':
            maturities = np.array([p.maturity for p in self.data])
            rates = np.array([p.rate for p in self.data])
            return np.interp(maturity, maturities, rates)
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def get_discount_factor(self, maturity: float) -> float:
        """Get discount factor."""
        return self.nss_model.get_discount_factor(maturity)
    
    def plot(self, save_path: Optional[str] = None):
        """Plot the yield curve."""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Plot observed points
        maturities = [p.maturity for p in self.data]
        rates = [p.rate * 100 for p in self.data]  # Convert to percentage
        ax.scatter(maturities, rates, color='blue', s=100, zorder=5, label='Observed')
        
        # Plot fitted NSS curve
        if self.nss_model.fitted:
            t_smooth = np.linspace(0.1, max(maturities) + 1, 100)
            r_smooth = self.nss_model.get_curve(t_smooth) * 100
            ax.plot(t_smooth, r_smooth, 'r-', linewidth=2, label='NSS Fitted')
        
        ax.set_xlabel('Maturity (Years)', fontsize=12)
        ax.set_ylabel('Yield (%)', fontsize=12)
        ax.set_title('Yield Curve', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return fig


def get_sample_treasury_curve() -> dict:
    """
    Return sample US Treasury yield curve data.
    Rates as decimals (0.05 = 5%).
    """
    return {
        0.25: 0.0525,   # 3-month
        0.5: 0.0510,    # 6-month
        1.0: 0.0480,    # 1-year
        2.0: 0.0445,    # 2-year
        3.0: 0.0430,    # 3-year
        5.0: 0.0420,    # 5-year
        7.0: 0.0425,    # 7-year
        10.0: 0.0435,   # 10-year
        20.0: 0.0465,   # 20-year
        30.0: 0.0450    # 30-year
    }


if __name__ == "__main__":
    # Demo
    print("=" * 60)
    print("YIELD CURVE MODULE DEMO")
    print("=" * 60)
    
    # Create yield curve
    yc = YieldCurve()
    yc.load_from_dict(get_sample_treasury_curve())
    
    # Fit NSS model
    params = yc.fit_nss()
    print("\nNSS Parameters:")
    for k, v in params.items():
        print(f"  {k}: {v:.6f}")
    
    # Get rates for various maturities
    print("\nInterpolated Rates:")
    for t in [0.5, 1, 2, 5, 10, 15, 30]:
        rate = yc.get_rate(t) * 100
        df = yc.get_discount_factor(t)
        print(f"  {t:4.1f}Y: {rate:6.3f}%  (DF: {df:.6f})")
    
    # Plot
    yc.plot('outputs/yield_curve.png')
    print("\n✓ Yield curve plot saved to outputs/yield_curve.png")
