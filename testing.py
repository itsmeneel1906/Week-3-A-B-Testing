import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

# 1. Sample A/B test data
data = {
    'Group': ['Control (A)', 'Variant (B)'],
    'Visitors': [1000, 1000],
    'Conversions': [120, 150]
}

df = pd.DataFrame(data)

# 2. Calculate conversion rates
df['Conversion Rate'] = df['Conversions'] / df['Visitors']

# 3. Calculate 95% Wilson confidence intervals
def wilson_interval(success, total):
    z = 1.96
    p = success / total
    denominator = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denominator
    margin = z * np.sqrt(
        p * (1 - p) / total + z**2 / (4 * total**2)
    ) / denominator
    return center - margin, center + margin

intervals = [
    wilson_interval(120, 1000),
    wilson_interval(150, 1000)
]

df['CI Lower'] = [x[0] for x in intervals]
df['CI Upper'] = [x[1] for x in intervals]

print("A/B TEST RESULTS")
print(df.to_string(index=False))

# 4. Two-proportion z-test
p1 = 120 / 1000
p2 = 150 / 1000

pooled = (120 + 150) / (1000 + 1000)
se = np.sqrt(pooled * (1 - pooled) * (1/1000 + 1/1000))

z_score = (p2 - p1) / se
p_value = 2 * (1 - norm.cdf(abs(z_score)))

print("\nHYPOTHESIS TEST")
print("Z Score:", round(float(z_score), 4))
print("P Value:", round(float(p_value), 4))

# 5. Confidence interval for difference (Newcombe method)
l1, u1 = intervals[0]
l2, u2 = intervals[1]
difference = p2 - p1

ci_lower = difference - np.sqrt((p2-l2)**2 + (u1-p1)**2)
ci_upper = difference + np.sqrt((u2-p2)**2 + (p1-l1)**2)

print("\n95% CI for difference:")
print(round(ci_lower * 100, 3), "to", round(ci_upper * 100, 3), "percentage points")

# 6. Final conclusion
if p_value < 0.05:
    print("\nConclusion: Variant B performs significantly better.")
else:
    print("\nConclusion: No statistically significant difference.")

# 7. Plot conversion rates with confidence intervals
rates = np.asarray(df['Conversion Rate'], dtype=float) * 100
lower = np.asarray(df['Conversion Rate'] - df['CI Lower'], dtype=float) * 100
upper = np.asarray(df['CI Upper'] - df['Conversion Rate'], dtype=float) * 100

plt.figure(figsize=(7, 5))
plt.bar(df['Group'], rates, yerr=[lower, upper],
        capsize=6, width=0.5)

plt.ylabel('Conversion Rate (%)')
plt.title('A/B Testing: Conversion Rate Comparison')
plt.ylim(0, 22)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()
