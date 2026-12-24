import sys
from pathlib import Path

# Add the dashboard folder to Python's import path
sys.path.insert(
    0,
    str(Path(__file__).resolve().parent / "dashboard")
)

from components.strategy_analysis import run_strategy_simulation

daily_returns, growth, metrics = run_strategy_simulation()

print("\n========== DAILY RETURNS ==========")
print(daily_returns.head())

print("\n========== CUMULATIVE GROWTH ==========")
print(growth.head())

print("\n========== STRATEGY METRICS ==========")
print(metrics.round(4))

print("\n========== VALIDATION ==========")
print("Strategies:", list(daily_returns.columns))
print("Observations:", len(daily_returns))
print("Missing values:", daily_returns.isna().sum().sum())
print("Growth shape:", growth.shape)
print("Metrics shape:", metrics.shape)