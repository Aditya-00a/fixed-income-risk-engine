"""
Risk Metrics Module
===================
Portfolio risk calculations including VaR, Expected Shortfall, and stress testing.

Methods implemented:
- Historical VaR
- Variance-Covariance (Parametric) VaR
- Monte Carlo VaR
- Expected Shortfall (CVaR)
- Stress Testing

Author: Aditya Sakhale
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import matplotlib.pyplot as plt
from bond_pricing import Bond, BondPricer, create_sample_portfolio
from yield_curve import YieldCurve, get_sample_treasury_curve


@dataclass
class VaRResult:
    """Value at Risk calculation result."""
    var_amount: float
    var_percentage: float
    confidence_level: float
    method: str
    holding_period: int
    expected_shortfall: Optional[float] = None


class RiskMetrics:
    """
    Portfolio risk metrics calculator.
    """
    
    def __init__(self, yield_curve: YieldCurve, pricer: BondPricer):
        self.yield_curve = yield_curve
        self.pricer = pricer
        self.historical_yields = None
        
    def generate_yield_scenarios(self, n_scenarios: int = 1000,
                                  volatility: float = 0.01,
                                  seed: int = 42) -> np.ndarray:
        """
        Generate yield change scenarios using normal distribution.
        
        Parameters:
        -----------
        n_scenarios : int
            Number of scenarios to generate
        volatility : float
            Annual yield volatility (standard deviation)
        seed : int
            Random seed for reproducibility
            
        Returns:
        --------
        array : Yield change scenarios
        """
        np.random.seed(seed)
        # Daily volatility = Annual vol / sqrt(252)
        daily_vol = volatility / np.sqrt(252)
        return np.random.normal(0, daily_vol, n_scenarios)
    
    def load_historical_yields(self, filepath: Optional[str] = None) -> pd.DataFrame:
        """
        Load historical yield data. Uses synthetic data if no file provided.
        """
        if filepath is None:
            # Generate synthetic historical yield changes
            np.random.seed(42)
            dates = pd.date_range(end=pd.Timestamp.today(), periods=252, freq='B')
            
            # Simulate yield changes with mean reversion
            changes = []
            maturities = [1, 2, 5, 10, 30]
            
            for mat in maturities:
                daily_vol = 0.01 / np.sqrt(252)  # ~100bp annual vol
                mat_changes = np.random.normal(0, daily_vol * (1 + mat/30), 252)
                changes.append(mat_changes)
            
            self.historical_yields = pd.DataFrame(
                np.array(changes).T,
                index=dates,
                columns=[f'{m}Y' for m in maturities]
            )
        else:
            self.historical_yields = pd.read_csv(filepath, index_col=0, parse_dates=True)
        
        return self.historical_yields
    
    def portfolio_value(self, portfolio: List[Bond]) -> float:
        """Calculate total portfolio value."""
        return sum(self.pricer.price(bond) for bond in portfolio)
    
    def portfolio_duration(self, portfolio: List[Bond]) -> float:
        """Calculate portfolio weighted average modified duration."""
        total_value = self.portfolio_value(portfolio)
        weighted_duration = sum(
            self.pricer.price(bond) * self.pricer.modified_duration(bond)
            for bond in portfolio
        )
        return weighted_duration / total_value
    
    def portfolio_convexity(self, portfolio: List[Bond]) -> float:
        """Calculate portfolio weighted average convexity."""
        total_value = self.portfolio_value(portfolio)
        weighted_convexity = sum(
            self.pricer.price(bond) * self.pricer.convexity(bond)
            for bond in portfolio
        )
        return weighted_convexity / total_value
    
    def historical_var(self, portfolio: List[Bond], 
                       confidence: float = 0.99,
                       holding_period: int = 1) -> VaRResult:
        """
        Calculate VaR using historical simulation.
        
        Uses historical yield changes to simulate portfolio P&L.
        """
        if self.historical_yields is None:
            self.load_historical_yields()
        
        portfolio_value = self.portfolio_value(portfolio)
        duration = self.portfolio_duration(portfolio)
        
        # Use 10Y yield changes as proxy (most common benchmark)
        if '10Y' in self.historical_yields.columns:
            yield_changes = self.historical_yields['10Y'].values
        else:
            yield_changes = self.historical_yields.iloc[:, 0].values
        
        # Scale for holding period
        if holding_period > 1:
            yield_changes = yield_changes * np.sqrt(holding_period)
        
        # Calculate P&L for each historical scenario
        pnl = -duration * portfolio_value * yield_changes
        
        # VaR at confidence level
        var_pct = np.percentile(pnl, (1 - confidence) * 100)
        var_amount = abs(var_pct)
        
        # Expected Shortfall (average of losses beyond VaR)
        es = abs(np.mean(pnl[pnl <= var_pct]))
        
        return VaRResult(
            var_amount=var_amount,
            var_percentage=var_amount / portfolio_value * 100,
            confidence_level=confidence,
            method='Historical',
            holding_period=holding_period,
            expected_shortfall=es
        )
    
    def parametric_var(self, portfolio: List[Bond],
                       confidence: float = 0.99,
                       holding_period: int = 1,
                       annual_volatility: float = 0.01) -> VaRResult:
        """
        Calculate VaR using variance-covariance (parametric) method.
        
        Assumes normal distribution of yield changes.
        """
        portfolio_value = self.portfolio_value(portfolio)
        duration = self.portfolio_duration(portfolio)
        convexity = self.portfolio_convexity(portfolio)
        
        # Daily volatility
        daily_vol = annual_volatility / np.sqrt(252)
        
        # Scale for holding period
        vol = daily_vol * np.sqrt(holding_period)
        
        # Z-score for confidence level
        z = stats.norm.ppf(confidence)
        
        # VaR = Duration × Portfolio Value × Yield Volatility × Z-score
        # (First-order approximation)
        var_amount = duration * portfolio_value * vol * z
        
        # Expected Shortfall for normal distribution
        es_multiplier = stats.norm.pdf(z) / (1 - confidence)
        es = duration * portfolio_value * vol * es_multiplier
        
        return VaRResult(
            var_amount=var_amount,
            var_percentage=var_amount / portfolio_value * 100,
            confidence_level=confidence,
            method='Parametric (Var-Cov)',
            holding_period=holding_period,
            expected_shortfall=es
        )
    
    def monte_carlo_var(self, portfolio: List[Bond],
                        confidence: float = 0.99,
                        holding_period: int = 1,
                        n_simulations: int = 10000,
                        annual_volatility: float = 0.01,
                        seed: int = 42) -> VaRResult:
        """
        Calculate VaR using Monte Carlo simulation.
        
        Simulates yield changes and full revaluation.
        """
        np.random.seed(seed)
        
        portfolio_value = self.portfolio_value(portfolio)
        duration = self.portfolio_duration(portfolio)
        convexity = self.portfolio_convexity(portfolio)
        
        # Daily volatility scaled for holding period
        daily_vol = annual_volatility / np.sqrt(252)
        vol = daily_vol * np.sqrt(holding_period)
        
        # Simulate yield changes
        yield_changes = np.random.normal(0, vol, n_simulations)
        
        # Calculate P&L using duration-convexity approximation
        # ΔP/P ≈ -D × Δy + 0.5 × C × (Δy)²
        pnl = portfolio_value * (
            -duration * yield_changes + 
            0.5 * convexity * yield_changes ** 2
        )
        
        # VaR at confidence level
        var_pct = np.percentile(pnl, (1 - confidence) * 100)
        var_amount = abs(var_pct)
        
        # Expected Shortfall
        es = abs(np.mean(pnl[pnl <= var_pct]))
        
        return VaRResult(
            var_amount=var_amount,
            var_percentage=var_amount / portfolio_value * 100,
            confidence_level=confidence,
            method=f'Monte Carlo ({n_simulations:,} sims)',
            holding_period=holding_period,
            expected_shortfall=es
        )
    
    def stress_test(self, portfolio: List[Bond], 
                    scenarios: Optional[Dict[str, float]] = None) -> pd.DataFrame:
        """
        Run stress tests on the portfolio.
        
        Parameters:
        -----------
        portfolio : List[Bond]
            Bond portfolio
        scenarios : dict
            Dictionary of scenario names to yield changes (in basis points)
            
        Returns:
        --------
        DataFrame : Stress test results
        """
        if scenarios is None:
            scenarios = {
                'Base Case': 0,
                'Parallel +50bp': 50,
                'Parallel +100bp': 100,
                'Parallel +200bp': 200,
                'Parallel -50bp': -50,
                'Parallel -100bp': -100,
                '2008 Financial Crisis': 150,
                '2020 COVID Shock': -125,
                '2022 Rate Hike': 250,
                'Stagflation': 300,
                'Deflation': -200,
                'Yield Curve Steepening': 100,  # Simplified
                'Yield Curve Flattening': -50,
                'Credit Spread Widening': 75,
                'Flight to Quality': -100
            }
        
        base_value = self.portfolio_value(portfolio)
        duration = self.portfolio_duration(portfolio)
        convexity = self.portfolio_convexity(portfolio)
        
        results = []
        for scenario_name, bp_change in scenarios.items():
            yield_change = bp_change / 10000  # Convert bp to decimal
            
            # Price change using duration-convexity
            pct_change = -duration * yield_change + 0.5 * convexity * yield_change ** 2
            new_value = base_value * (1 + pct_change)
            pnl = new_value - base_value
            
            results.append({
                'Scenario': scenario_name,
                'Yield Change (bp)': bp_change,
                'Portfolio Value': new_value,
                'P&L': pnl,
                'P&L (%)': pct_change * 100
            })
        
        return pd.DataFrame(results)
    
    def generate_risk_report(self, portfolio: List[Bond],
                             output_dir: str = 'outputs') -> dict:
        """
        Generate comprehensive risk report.
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Portfolio metrics
        portfolio_value = self.portfolio_value(portfolio)
        duration = self.portfolio_duration(portfolio)
        convexity = self.portfolio_convexity(portfolio)
        
        # VaR calculations (99% confidence, 1-day)
        hist_var = self.historical_var(portfolio, confidence=0.99, holding_period=1)
        param_var = self.parametric_var(portfolio, confidence=0.99, holding_period=1)
        mc_var = self.monte_carlo_var(portfolio, confidence=0.99, holding_period=1)
        
        # 10-day VaR for regulatory purposes
        var_10d = self.parametric_var(portfolio, confidence=0.99, holding_period=10)
        
        # Stress tests
        stress_results = self.stress_test(portfolio)
        
        # Create visualizations
        self._plot_var_comparison(hist_var, param_var, mc_var, output_dir)
        self._plot_stress_test(stress_results, output_dir)
        
        report = {
            'portfolio_metrics': {
                'total_value': portfolio_value,
                'modified_duration': duration,
                'convexity': convexity,
                'number_of_positions': len(portfolio)
            },
            'var_1day_99': {
                'historical': hist_var,
                'parametric': param_var,
                'monte_carlo': mc_var
            },
            'var_10day_99': var_10d,
            'stress_test': stress_results,
            'worst_case_loss': stress_results['P&L'].min()
        }
        
        return report
    
    def _plot_var_comparison(self, hist_var: VaRResult, param_var: VaRResult,
                             mc_var: VaRResult, output_dir: str):
        """Plot VaR comparison chart."""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        methods = ['Historical', 'Parametric', 'Monte Carlo']
        var_values = [hist_var.var_amount, param_var.var_amount, mc_var.var_amount]
        es_values = [hist_var.expected_shortfall, param_var.expected_shortfall, 
                     mc_var.expected_shortfall]
        
        x = np.arange(len(methods))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, [v/1000 for v in var_values], width, 
                       label='VaR (99%)', color='steelblue')
        bars2 = ax.bar(x + width/2, [v/1000 for v in es_values], width,
                       label='Expected Shortfall', color='coral')
        
        ax.set_xlabel('Method')
        ax.set_ylabel('Amount ($000s)')
        ax.set_title('Value at Risk Comparison (1-Day, 99% Confidence)', 
                     fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(methods)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for bar in bars1:
            height = bar.get_height()
            ax.annotate(f'${height:.1f}K',
                       xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/var_comparison.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def _plot_stress_test(self, stress_results: pd.DataFrame, output_dir: str):
        """Plot stress test results."""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Sort by P&L
        df = stress_results.sort_values('P&L')
        
        colors = ['red' if x < 0 else 'green' for x in df['P&L']]
        bars = ax.barh(df['Scenario'], df['P&L'] / 1000, color=colors, alpha=0.7)
        
        ax.axvline(x=0, color='black', linewidth=0.5)
        ax.set_xlabel('P&L ($000s)')
        ax.set_title('Stress Test Results', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        
        # Add value labels
        for bar, val in zip(bars, df['P&L']):
            width = bar.get_width()
            label_x = width + (1 if width >= 0 else -1)
            ax.annotate(f'${val/1000:.1f}K',
                       xy=(width, bar.get_y() + bar.get_height()/2),
                       xytext=(5 if width >= 0 else -5, 0),
                       textcoords="offset points",
                       ha='left' if width >= 0 else 'right',
                       va='center', fontsize=8)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/stress_test.png', dpi=150, bbox_inches='tight')
        plt.close()


if __name__ == "__main__":
    print("=" * 60)
    print("RISK METRICS MODULE DEMO")
    print("=" * 60)
    
    # Setup
    yc = YieldCurve()
    yc.load_from_dict(get_sample_treasury_curve())
    yc.fit_nss()
    
    pricer = BondPricer(yc)
    risk = RiskMetrics(yc, pricer)
    
    # Load historical data
    risk.load_historical_yields()
    
    # Create portfolio
    portfolio = create_sample_portfolio()
    
    # Generate report
    print("\nGenerating Risk Report...")
    report = risk.generate_risk_report(portfolio)
    
    # Display results
    print("\n" + "=" * 60)
    print("PORTFOLIO RISK SUMMARY")
    print("=" * 60)
    
    pm = report['portfolio_metrics']
    print(f"\nPortfolio Value:     ${pm['total_value']:>15,.2f}")
    print(f"Modified Duration:   {pm['modified_duration']:>15.2f} years")
    print(f"Convexity:          {pm['convexity']:>15.2f}")
    print(f"Number of Positions: {pm['number_of_positions']:>15}")
    
    print("\n" + "-" * 60)
    print("VALUE AT RISK (1-Day, 99% Confidence)")
    print("-" * 60)
    for method, var in report['var_1day_99'].items():
        print(f"\n{var.method}:")
        print(f"  VaR:               ${var.var_amount:>12,.2f} ({var.var_percentage:.2f}%)")
        print(f"  Expected Shortfall: ${var.expected_shortfall:>12,.2f}")
    
    print(f"\n10-Day VaR (99%):    ${report['var_10day_99'].var_amount:>12,.2f}")
    
    print("\n" + "-" * 60)
    print("STRESS TEST RESULTS")
    print("-" * 60)
    print(report['stress_test'].to_string(index=False))
    
    print(f"\n✓ Worst Case Loss: ${report['worst_case_loss']:,.2f}")
    print("\n✓ Charts saved to outputs/")
