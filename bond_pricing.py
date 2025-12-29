"""
Bond Pricing Module
===================
Comprehensive bond valuation and analytics.

Supports:
- Treasury bonds (zero-coupon and coupon)
- Corporate bonds
- Callable bonds
- Floating rate notes (FRN)

Author: Aditya Sakhale
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from enum import Enum
from datetime import datetime, timedelta
from yield_curve import YieldCurve, get_sample_treasury_curve


class BondType(Enum):
    """Bond type enumeration."""
    TREASURY = "Treasury"
    CORPORATE = "Corporate"
    CALLABLE = "Callable"
    FLOATING = "Floating Rate"
    ZERO_COUPON = "Zero Coupon"


@dataclass
class Bond:
    """
    Bond instrument representation.
    
    Parameters:
    -----------
    face_value : float
        Par/face value of the bond
    coupon_rate : float
        Annual coupon rate (as decimal, 0.05 = 5%)
    maturity : float
        Time to maturity in years
    frequency : int
        Coupon payments per year (1=annual, 2=semi-annual, 4=quarterly)
    bond_type : BondType
        Type of bond
    credit_spread : float
        Credit spread over risk-free rate (for corporate bonds)
    call_price : float
        Call price for callable bonds
    call_date : float
        Years until first call date
    """
    face_value: float = 1000.0
    coupon_rate: float = 0.05
    maturity: float = 10.0
    frequency: int = 2
    bond_type: BondType = BondType.TREASURY
    credit_spread: float = 0.0
    call_price: Optional[float] = None
    call_date: Optional[float] = None
    name: str = "Bond"
    
    def __post_init__(self):
        if self.bond_type == BondType.CALLABLE:
            if self.call_price is None:
                self.call_price = self.face_value * 1.02
            if self.call_date is None:
                self.call_date = self.maturity / 2


class BondPricer:
    """
    Bond pricing engine with multiple valuation methods.
    """
    
    def __init__(self, yield_curve: YieldCurve):
        self.yield_curve = yield_curve
        
    def get_cash_flows(self, bond: Bond) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate cash flow schedule.
        
        Returns:
        --------
        times : array of cash flow times (in years)
        amounts : array of cash flow amounts
        """
        coupon = bond.face_value * bond.coupon_rate / bond.frequency
        n_payments = int(bond.maturity * bond.frequency)
        
        times = np.array([(i + 1) / bond.frequency for i in range(n_payments)])
        amounts = np.full(n_payments, coupon)
        amounts[-1] += bond.face_value  # Add principal at maturity
        
        return times, amounts
    
    def price(self, bond: Bond, yield_override: Optional[float] = None) -> float:
        """
        Calculate bond price using discounted cash flows.
        
        Parameters:
        -----------
        bond : Bond
            Bond to price
        yield_override : float, optional
            Use this yield instead of curve rates
            
        Returns:
        --------
        float : Bond price
        """
        times, cash_flows = self.get_cash_flows(bond)
        
        if yield_override is not None:
            # Use flat yield
            discount_factors = np.exp(-yield_override * times)
        else:
            # Use yield curve + credit spread
            discount_factors = np.array([
                np.exp(-(self.yield_curve.get_rate(t) + bond.credit_spread) * t)
                for t in times
            ])
        
        return np.sum(cash_flows * discount_factors)
    
    def yield_to_maturity(self, bond: Bond, market_price: float, 
                          precision: float = 1e-8) -> float:
        """
        Calculate yield to maturity using Newton-Raphson method.
        
        Parameters:
        -----------
        bond : Bond
            Bond instrument
        market_price : float
            Current market price
        precision : float
            Convergence precision
            
        Returns:
        --------
        float : Yield to maturity (as decimal)
        """
        # Initial guess
        ytm = bond.coupon_rate
        
        for _ in range(100):
            price = self.price(bond, yield_override=ytm)
            
            # Calculate price sensitivity (duration-based)
            dy = 0.0001
            price_up = self.price(bond, yield_override=ytm + dy)
            price_down = self.price(bond, yield_override=ytm - dy)
            dP_dy = (price_up - price_down) / (2 * dy)
            
            # Newton-Raphson update
            diff = price - market_price
            if abs(diff) < precision:
                break
            
            ytm = ytm - diff / dP_dy
            
        return ytm
    
    def macaulay_duration(self, bond: Bond, ytm: Optional[float] = None) -> float:
        """
        Calculate Macaulay duration.
        
        Duration = Σ(t × PV(CF_t)) / Price
        """
        times, cash_flows = self.get_cash_flows(bond)
        
        if ytm is None:
            ytm = self.yield_curve.get_rate(bond.maturity) + bond.credit_spread
        
        discount_factors = np.exp(-ytm * times)
        pv_cash_flows = cash_flows * discount_factors
        price = np.sum(pv_cash_flows)
        
        return np.sum(times * pv_cash_flows) / price
    
    def modified_duration(self, bond: Bond, ytm: Optional[float] = None) -> float:
        """
        Calculate modified duration.
        
        Modified Duration = Macaulay Duration / (1 + y/k)
        where k is the compounding frequency
        """
        if ytm is None:
            ytm = self.yield_curve.get_rate(bond.maturity) + bond.credit_spread
            
        mac_dur = self.macaulay_duration(bond, ytm)
        return mac_dur / (1 + ytm / bond.frequency)
    
    def effective_duration(self, bond: Bond, dy: float = 0.0001) -> float:
        """
        Calculate effective duration (numerical).
        
        ED = (P(-Δy) - P(+Δy)) / (2 × P × Δy)
        """
        price = self.price(bond)
        
        # Shift yield curve up and down
        ytm = self.yield_curve.get_rate(bond.maturity) + bond.credit_spread
        price_up = self.price(bond, yield_override=ytm + dy)
        price_down = self.price(bond, yield_override=ytm - dy)
        
        return (price_down - price_up) / (2 * price * dy)
    
    def convexity(self, bond: Bond, ytm: Optional[float] = None) -> float:
        """
        Calculate bond convexity.
        
        Convexity = Σ(t × (t+1) × PV(CF_t)) / (Price × (1+y)²)
        """
        times, cash_flows = self.get_cash_flows(bond)
        
        if ytm is None:
            ytm = self.yield_curve.get_rate(bond.maturity) + bond.credit_spread
        
        discount_factors = np.exp(-ytm * times)
        pv_cash_flows = cash_flows * discount_factors
        price = np.sum(pv_cash_flows)
        
        # Continuous convexity
        weighted_sum = np.sum(times ** 2 * pv_cash_flows)
        return weighted_sum / price
    
    def key_rate_duration(self, bond: Bond, 
                          key_rates: List[float] = [1, 2, 5, 10, 30],
                          dy: float = 0.0001) -> dict:
        """
        Calculate key rate durations.
        
        Measures sensitivity to shifts at specific points on the yield curve.
        """
        base_price = self.price(bond)
        krd = {}
        
        for key_rate in key_rates:
            # Store original rate
            original_rate = self.yield_curve.get_rate(key_rate)
            
            # Bump rate at key maturity (simplified - just affects bonds at that maturity)
            # In practice, would interpolate the bump across the curve
            if abs(bond.maturity - key_rate) < 0.5:
                ytm = self.yield_curve.get_rate(bond.maturity) + bond.credit_spread
                price_up = self.price(bond, yield_override=ytm + dy)
                price_down = self.price(bond, yield_override=ytm - dy)
                krd[key_rate] = (price_down - price_up) / (2 * base_price * dy)
            else:
                krd[key_rate] = 0.0
        
        return krd
    
    def dv01(self, bond: Bond) -> float:
        """
        Calculate DV01 (Dollar Value of 01 basis point).
        
        DV01 = Modified Duration × Price × 0.0001
        """
        price = self.price(bond)
        mod_dur = self.modified_duration(bond)
        return mod_dur * price * 0.0001
    
    def price_change_estimate(self, bond: Bond, yield_change: float) -> dict:
        """
        Estimate price change using duration and convexity.
        
        ΔP/P ≈ -Duration × Δy + 0.5 × Convexity × (Δy)²
        """
        price = self.price(bond)
        mod_dur = self.modified_duration(bond)
        conv = self.convexity(bond)
        
        # Duration effect
        duration_effect = -mod_dur * yield_change
        
        # Convexity adjustment
        convexity_effect = 0.5 * conv * yield_change ** 2
        
        # Total estimated change
        total_pct_change = duration_effect + convexity_effect
        
        # Actual price change (for comparison)
        ytm = self.yield_curve.get_rate(bond.maturity) + bond.credit_spread
        new_price = self.price(bond, yield_override=ytm + yield_change)
        actual_change = (new_price - price) / price
        
        return {
            'duration_effect': duration_effect,
            'convexity_effect': convexity_effect,
            'estimated_change': total_pct_change,
            'actual_change': actual_change,
            'estimation_error': total_pct_change - actual_change
        }
    
    def get_analytics(self, bond: Bond) -> dict:
        """
        Get comprehensive bond analytics.
        """
        price = self.price(bond)
        ytm = self.yield_to_maturity(bond, price)
        
        return {
            'name': bond.name,
            'type': bond.bond_type.value,
            'face_value': bond.face_value,
            'coupon_rate': bond.coupon_rate * 100,
            'maturity': bond.maturity,
            'price': price,
            'yield_to_maturity': ytm * 100,
            'current_yield': (bond.coupon_rate * bond.face_value / price) * 100,
            'macaulay_duration': self.macaulay_duration(bond, ytm),
            'modified_duration': self.modified_duration(bond, ytm),
            'effective_duration': self.effective_duration(bond),
            'convexity': self.convexity(bond, ytm),
            'dv01': self.dv01(bond)
        }


def create_sample_portfolio() -> List[Bond]:
    """Create a sample bond portfolio."""
    return [
        Bond(
            name="US Treasury 5Y",
            face_value=100000,
            coupon_rate=0.045,
            maturity=5.0,
            frequency=2,
            bond_type=BondType.TREASURY
        ),
        Bond(
            name="US Treasury 10Y",
            face_value=150000,
            coupon_rate=0.0425,
            maturity=10.0,
            frequency=2,
            bond_type=BondType.TREASURY
        ),
        Bond(
            name="US Treasury 30Y",
            face_value=75000,
            coupon_rate=0.0475,
            maturity=30.0,
            frequency=2,
            bond_type=BondType.TREASURY
        ),
        Bond(
            name="Corp Bond A-Rated",
            face_value=100000,
            coupon_rate=0.055,
            maturity=7.0,
            frequency=2,
            bond_type=BondType.CORPORATE,
            credit_spread=0.012
        ),
        Bond(
            name="Corp Bond BBB-Rated",
            face_value=50000,
            coupon_rate=0.065,
            maturity=5.0,
            frequency=2,
            bond_type=BondType.CORPORATE,
            credit_spread=0.020
        ),
        Bond(
            name="Callable Corp Bond",
            face_value=75000,
            coupon_rate=0.06,
            maturity=10.0,
            frequency=2,
            bond_type=BondType.CALLABLE,
            credit_spread=0.015,
            call_price=102.0,
            call_date=5.0
        )
    ]


if __name__ == "__main__":
    print("=" * 60)
    print("BOND PRICING MODULE DEMO")
    print("=" * 60)
    
    # Create yield curve
    yc = YieldCurve()
    yc.load_from_dict(get_sample_treasury_curve())
    yc.fit_nss()
    
    # Create pricer
    pricer = BondPricer(yc)
    
    # Create sample portfolio
    portfolio = create_sample_portfolio()
    
    # Price and analyze each bond
    print("\n" + "-" * 80)
    print(f"{'Bond Name':<25} {'Price':>10} {'YTM':>8} {'ModDur':>8} {'Convex':>10} {'DV01':>10}")
    print("-" * 80)
    
    for bond in portfolio:
        analytics = pricer.get_analytics(bond)
        print(f"{analytics['name']:<25} "
              f"${analytics['price']:>9,.2f} "
              f"{analytics['yield_to_maturity']:>7.2f}% "
              f"{analytics['modified_duration']:>8.2f} "
              f"{analytics['convexity']:>10.2f} "
              f"${analytics['dv01']:>9.2f}")
    
    print("-" * 80)
    
    # Demo price change estimation
    print("\n\nPrice Change Analysis (for 100bp yield increase):")
    print("-" * 60)
    test_bond = portfolio[1]  # 10Y Treasury
    change = pricer.price_change_estimate(test_bond, 0.01)
    print(f"Bond: {test_bond.name}")
    print(f"  Duration effect:  {change['duration_effect']*100:>8.3f}%")
    print(f"  Convexity effect: {change['convexity_effect']*100:>8.3f}%")
    print(f"  Estimated change: {change['estimated_change']*100:>8.3f}%")
    print(f"  Actual change:    {change['actual_change']*100:>8.3f}%")
    print(f"  Estimation error: {change['estimation_error']*100:>8.4f}%")
