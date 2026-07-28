"""Parse comprehensive validation results and create summary."""
import json
import numpy as np

with open('results/v2_comprehensive_validation.json', 'r') as f:
    results = json.load(f)

print("="*70)
print("COMPREHENSIVE V2-B VALIDATION SUMMARY")
print("="*70)
print()

all_improvements = []

for dataset in ['etth1', 'weather', 'exchangerate']:
    print(f"{dataset.upper()}")
    print("-"*70)
    print(f"{'Horizon':<10} {'Baseline MSE':<20} {'V2-B MSE':<20} {'Improvement':<12}")
    print("-"*70)
    
    for horizon in ['96', '192', '336', '720']:
        baseline_mse = results[dataset][horizon]['baseline']['mean_mse']
        baseline_std = results[dataset][horizon]['baseline']['std_mse']
        v2_mse = results[dataset][horizon]['v2_no_aggregation']['mean_mse']
        v2_std = results[dataset][horizon]['v2_no_aggregation']['std_mse']
        
        improvement = (baseline_mse - v2_mse) / baseline_mse * 100
        all_improvements.append(improvement)
        
        baseline_str = f"{baseline_mse:.4f}±{baseline_std:.4f}"
        v2_str = f"{v2_mse:.4f}±{v2_std:.4f}"
        imp_str = f"{improvement:+.2f}%"
        
        print(f"{horizon:<10} {baseline_str:<20} {v2_str:<20} {imp_str:<12}")
    
    print()

print("="*70)
print("OVERALL STATISTICS")
print("="*70)
print(f"Total configurations: {len(all_improvements)}")
print(f"Successful improvements: {sum(1 for x in all_improvements if x > 0)}/{len(all_improvements)}")
print(f"Average improvement: {np.mean(all_improvements):+.2f}%")
print(f"Best improvement: {max(all_improvements):+.2f}%")
print(f"Worst improvement: {min(all_improvements):+.2f}%")
print(f"Median improvement: {np.median(all_improvements):+.2f}%")
