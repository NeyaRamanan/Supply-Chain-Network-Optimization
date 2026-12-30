"""
Week 4: Supply Chain Network Optimization Using Python
Install dependency if needed: pip install scipy numpy pandas matplotlib
Run: python week4_supply_chain_optimization.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linprog

warehouses = ["Chennai", "Bengaluru", "Hyderabad"]
centres = ["Coimbatore", "Kochi", "Vijayawada", "Mysuru"]

# Hypothetical transportation cost per unit (₹ cost units)
cost = np.array([
    [4, 6, 9, 7],
    [5, 4, 7, 6],
    [8, 7, 4, 5]
], dtype=float)

# Hypothetical delivery time in hours
time = np.array([
    [8, 12, 20, 16],
    [12, 7, 14, 10],
    [20, 16, 8, 12]
], dtype=float)

demand = np.array([250, 300, 200, 250], dtype=float)

def solve_network(capacity):
    """Minimize shipping cost while satisfying demand and warehouse limits."""
    n_wh, n_dc = cost.shape
    c = cost.flatten()

    # Each distribution centre must receive exactly its demand.
    A_eq, b_eq = [], []
    for j in range(n_dc):
        row = np.zeros(n_wh * n_dc)
        for i in range(n_wh):
            row[i * n_dc + j] = 1
        A_eq.append(row)
        b_eq.append(demand[j])

    # Shipments leaving each warehouse cannot exceed its capacity.
    A_ub, b_ub = [], []
    for i in range(n_wh):
        row = np.zeros(n_wh * n_dc)
        row[i * n_dc:(i + 1) * n_dc] = 1
        A_ub.append(row)
        b_ub.append(capacity[i])

    result = linprog(
        c,
        A_ub=np.array(A_ub), b_ub=np.array(b_ub),
        A_eq=np.array(A_eq), b_eq=np.array(b_eq),
        bounds=(0, None), method="highs"
    )
    if not result.success:
        raise RuntimeError("Optimization failed: " + result.message)

    shipments = result.x.reshape(n_wh, n_dc)
    total_hours = float((time * shipments).sum())
    average_time = total_hours / demand.sum()
    return shipments, float(result.fun), average_time

scenarios = {
    "Normal network": [500, 400, 350],
    "Bengaluru capacity reduced": [500, 300, 350]
}

summary = []
for scenario, capacity in scenarios.items():
    shipments, total_cost, avg_time = solve_network(capacity)
    print("\\n" + scenario)
    print(pd.DataFrame(shipments, index=warehouses, columns=centres).round(2))
    print(f"Total cost: {total_cost:.2f}")
    print(f"Average delivery time: {avg_time:.2f} hours")
    print(f"Total shipped: {shipments.sum():.0f} units")
    summary.append({
        "Scenario": scenario,
        "Total cost": total_cost,
        "Average delivery time (hours)": avg_time
    })

summary_df = pd.DataFrame(summary)
print("\\nSCENARIO COMPARISON")
print(summary_df.to_string(index=False))

# Visualize total cost under the two configurations.
plt.figure(figsize=(8, 5))
plt.bar(summary_df["Scenario"], summary_df["Total cost"])
plt.ylabel("Total transportation cost (₹ cost units)")
plt.title("Supply Chain Optimization: Scenario Comparison")
plt.xticks(rotation=10, ha="right")
plt.tight_layout()
plt.savefig("week4_cost_comparison.png", dpi=180)
plt.show()

# Export results for documentation or further analysis.
summary_df.to_csv("week4_scenario_summary.csv", index=False)
