"""
Fixed Income Portfolio Risk Engine
==================================
Main entry point for the portfolio risk management system.

Features:
- Nelson-Siegel-Svensson yield curve modeling
- Bond pricing (Treasury, Corporate, Callable)
- Duration & Convexity analytics
- VaR (Historical, Parametric, Monte Carlo)
- Expected Shortfall (CVaR)
- Stress Testing (15+ scenarios)
- Comprehensive reporting

Author: Aditya Sakhale
Project: Portfolio - Fixed Income Risk Engine
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime

from yield_curve import YieldCurve, get_sample_treasury_curve
from bond_pricing import Bond, BondPricer, BondType, create_sample_portfolio
from risk_metrics import RiskMetrics


def print_header(text: str):
    """Print formatted header."""
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70)


def print_section(text: str):
    """Print formatted section header."""
    print("\n" + "-" * 70)
    print(f"  {text}")
    print("-" * 70)


def main():
    """
    Main execution pipeline for the Fixed Income Portfolio Risk Engine.
    """
    print_header("FIXED INCOME PORTFOLIO RISK ENGINE")
    print(f"  Run Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    # Create output directory
    os.makedirs('outputs', exist_ok=True)
    
    # =========================================================================
    # STEP 1: Build Yield Curve
    # =========================================================================
    print_section("1. YIELD CURVE CONSTRUCTION")
    
    # Load Treasury data
    treasury_data = get_sample_treasury_curve()
    print("\nTreasury Yields (Input):")
    for mat, rate in treasury_data.items():
        print(f"  {mat:5.2f}Y: {rate*100:6.3f}%")
    
    # Fit Nelson-Siegel-Svensson model
    yc = YieldCurve()
    yc.load_from_dict(treasury_data)
    nss_params = yc.fit_nss()
    
    print("\nNSS Model Parameters:")
    for param, value in nss_params.items():
        print(f"  {param}: {value:>10.6f}")
    
    # Plot yield curve
    yc.plot('outputs/yield_curve.png')
    print("\n✓ Yield curve chart saved to outputs/yield_curve.png")
    
    # =========================================================================
    # STEP 2: Portfolio Construction
    # =========================================================================
    print_section("2. PORTFOLIO CONSTRUCTION")
    
    portfolio = create_sample_portfolio()
    pricer = BondPricer(yc)
    
    print(f"\nPortfolio contains {len(portfolio)} bonds:\n")
    
    # Display portfolio
    portfolio_data = []
    for bond in portfolio:
        analytics = pricer.get_analytics(bond)
        portfolio_data.append({
            'Name': bond.name,
            'Type': bond.bond_type.value,
            'Face Value': bond.face_value,
            'Coupon': f"{bond.coupon_rate*100:.2f}%",
            'Maturity': f"{bond.maturity:.1f}Y",
            'Price': analytics['price'],
            'YTM': f"{analytics['yield_to_maturity']:.2f}%",
            'Mod Duration': analytics['modified_duration'],
            'Convexity': analytics['convexity']
        })
    
    portfolio_df = pd.DataFrame(portfolio_data)
    print(portfolio_df.to_string(index=False))
    
    # Save to CSV
    portfolio_df.to_csv('outputs/portfolio_holdings.csv', index=False)
    print("\n✓ Portfolio holdings saved to outputs/portfolio_holdings.csv")
    
    # =========================================================================
    # STEP 3: Portfolio Analytics
    # =========================================================================
    print_section("3. PORTFOLIO ANALYTICS")
    
    risk_engine = RiskMetrics(yc, pricer)
    
    total_value = risk_engine.portfolio_value(portfolio)
    port_duration = risk_engine.portfolio_duration(portfolio)
    port_convexity = risk_engine.portfolio_convexity(portfolio)
    
    # Calculate portfolio DV01
    port_dv01 = sum(pricer.dv01(bond) for bond in portfolio)
    
    print(f"\n  Total Portfolio Value:    ${total_value:>15,.2f}")
    print(f"  Portfolio Duration:       {port_duration:>15.2f} years")
    print(f"  Portfolio Convexity:      {port_convexity:>15.2f}")
    print(f"  Portfolio DV01:           ${port_dv01:>15,.2f}")
    print(f"  10bp Move Impact:         ${port_dv01 * 10:>15,.2f}")
    print(f"  100bp Move Impact:        ${port_dv01 * 100:>15,.2f}")
    
    # =========================================================================
    # STEP 4: Value at Risk Calculations
    # =========================================================================
    print_section("4. VALUE AT RISK ANALYSIS")
    
    # Load historical data for simulation
    risk_engine.load_historical_yields()
    
    # Calculate VaR using all three methods
    confidence_levels = [0.95, 0.99]
    holding_periods = [1, 10]
    
    var_results = []
    
    for conf in confidence_levels:
        for period in holding_periods:
            hist_var = risk_engine.historical_var(portfolio, conf, period)
            param_var = risk_engine.parametric_var(portfolio, conf, period)
            mc_var = risk_engine.monte_carlo_var(portfolio, conf, period)
            
            var_results.extend([
                {
                    'Confidence': f"{conf*100:.0f}%",
                    'Holding Period': f"{period}D",
                    'Method': 'Historical',
                    'VaR ($)': hist_var.var_amount,
                    'VaR (%)': hist_var.var_percentage,
                    'ES ($)': hist_var.expected_shortfall
                },
                {
                    'Confidence': f"{conf*100:.0f}%",
                    'Holding Period': f"{period}D",
                    'Method': 'Parametric',
                    'VaR ($)': param_var.var_amount,
                    'VaR (%)': param_var.var_percentage,
                    'ES ($)': param_var.expected_shortfall
                },
                {
                    'Confidence': f"{conf*100:.0f}%",
                    'Holding Period': f"{period}D",
                    'Method': 'Monte Carlo',
                    'VaR ($)': mc_var.var_amount,
                    'VaR (%)': mc_var.var_percentage,
                    'ES ($)': mc_var.expected_shortfall
                }
            ])
    
    var_df = pd.DataFrame(var_results)
    
    # Display 1-day 99% VaR prominently
    print("\n1-Day VaR (99% Confidence):")
    print("-" * 50)
    for _, row in var_df[(var_df['Confidence'] == '99%') & 
                          (var_df['Holding Period'] == '1D')].iterrows():
        print(f"  {row['Method']:<15} VaR: ${row['VaR ($)']:>12,.2f} "
              f"({row['VaR (%)']:.2f}%)  ES: ${row['ES ($)']:>12,.2f}")
    
    print("\n10-Day VaR (99% Confidence) - Regulatory:")
    print("-" * 50)
    for _, row in var_df[(var_df['Confidence'] == '99%') & 
                          (var_df['Holding Period'] == '10D')].iterrows():
        print(f"  {row['Method']:<15} VaR: ${row['VaR ($)']:>12,.2f} "
              f"({row['VaR (%)']:.2f}%)  ES: ${row['ES ($)']:>12,.2f}")
    
    # Save VaR results
    var_df.to_csv('outputs/var_analysis.csv', index=False)
    print("\n✓ VaR analysis saved to outputs/var_analysis.csv")
    
    # =========================================================================
    # STEP 5: Stress Testing
    # =========================================================================
    print_section("5. STRESS TESTING")
    
    stress_results = risk_engine.stress_test(portfolio)
    
    print("\nStress Scenario Results:")
    print("-" * 70)
    print(f"{'Scenario':<30} {'Δ Yield (bp)':>12} {'P&L ($)':>15} {'P&L (%)':>10}")
    print("-" * 70)
    
    for _, row in stress_results.iterrows():
        print(f"{row['Scenario']:<30} {row['Yield Change (bp)']:>12.0f} "
              f"${row['P&L']:>14,.2f} {row['P&L (%)']:>9.2f}%")
    
    print("-" * 70)
    print(f"\n  Worst Case Scenario: {stress_results.loc[stress_results['P&L'].idxmin(), 'Scenario']}")
    print(f"  Maximum Loss:        ${stress_results['P&L'].min():,.2f}")
    print(f"  Best Case Scenario:  {stress_results.loc[stress_results['P&L'].idxmax(), 'Scenario']}")
    print(f"  Maximum Gain:        ${stress_results['P&L'].max():,.2f}")
    
    # Save stress test results
    stress_results.to_csv('outputs/stress_test_results.csv', index=False)
    print("\n✓ Stress test results saved to outputs/stress_test_results.csv")
    
    # =========================================================================
    # STEP 6: Generate Risk Report
    # =========================================================================
    print_section("6. GENERATING RISK REPORT")
    
    report = risk_engine.generate_risk_report(portfolio)
    
    print("\n✓ VaR comparison chart saved to outputs/var_comparison.png")
    print("✓ Stress test chart saved to outputs/stress_test.png")
    
    # =========================================================================
    # SUMMARY
    # =========================================================================
    print_header("RISK REPORT SUMMARY")
    
    print(f"""
    Portfolio Summary
    -----------------
    Total Value:           ${total_value:>15,.2f}
    Modified Duration:     {port_duration:>15.2f} years
    Portfolio Convexity:   {port_convexity:>15.2f}
    
    Risk Metrics (1-Day, 99%)
    -------------------------
    Parametric VaR:        ${param_var.var_amount:>15,.2f}
    Monte Carlo VaR:       ${mc_var.var_amount:>15,.2f}
    Expected Shortfall:    ${param_var.expected_shortfall:>15,.2f}
    
    Regulatory Capital (10-Day, 99%)
    --------------------------------
    VaR:                   ${report['var_10day_99'].var_amount:>15,.2f}
    
    Stress Test Range
    -----------------
    Worst Case Loss:       ${stress_results['P&L'].min():>15,.2f}
    Best Case Gain:        ${stress_results['P&L'].max():>15,.2f}
    """)
    
    print("=" * 70)
    print("  ANALYSIS COMPLETE")
    print("=" * 70)
    print("\nOutput files generated:")
    print("  • outputs/yield_curve.png")
    print("  • outputs/portfolio_holdings.csv")
    print("  • outputs/var_analysis.csv")
    print("  • outputs/var_comparison.png")
    print("  • outputs/stress_test_results.csv")
    print("  • outputs/stress_test.png")
    print("\n")
    
    return report


if __name__ == "__main__":
    report = main()
