"""Prompt-level bootstrap confidence intervals for the robustness matrix."""
import argparse, csv, json, random, statistics
from collections import defaultdict
from pathlib import Path


def bootstrap_ci(values, stat, seed=0, n=5000):
    rng=random.Random(seed)
    vals=list(values)
    boots=[]
    for _ in range(n):
        draw=[vals[rng.randrange(len(vals))] for _ in vals]
        boots.append(stat(draw))
    boots.sort()
    return boots[int(.025*n)], boots[int(.975*n)]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--results-dir', required=True)
    a=p.parse_args()
    dest=Path(a.results_dir)
    with (dest/'per_prompt_results.csv').open(newline='') as f:
        data=list(csv.DictReader(f))
    groups=defaultdict(list)
    for row in data:
        groups[(int(row['cache_size']),row['predictor'])].append(row)
    result=[]
    for (cap,method), group in sorted(groups.items()):
        prompts=[x['prompt_id'] for x in group]
        assert len(prompts)==len(set(prompts)),f'Duplicate prompt in {cap}/{method}'
        vals=[float(x['latency_change_pct']) for x in group]
        med=statistics.median(vals)
        mean=statistics.mean(vals)
        med_ci=bootstrap_ci(vals,statistics.median,seed=cap+42)
        mean_ci=bootstrap_ci(vals,statistics.mean,seed=cap+43)
        result.append({'cache_size':cap,'predictor':method,'n_prompts':len(vals),
                       'median_change_pct':med, 'median_ci_low':med_ci[0],'median_ci_high':med_ci[1],
                       'mean_change_pct':mean,'mean_ci_low':mean_ci[0],'mean_ci_high':mean_ci[1],
                       'prompts_faster':sum(x<0 for x in vals)})
    with (dest/'robustness_bootstrap.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
    (dest/'robustness_bootstrap.json').write_text(json.dumps(result,indent=2)+'\n')
    for x in result:
        print(f"cache={x['cache_size']:2} {x['predictor']:>4}: median={x['median_change_pct']:+.2f}% "
              f"95% prompt-bootstrap CI [{x['median_ci_low']:+.2f}%, {x['median_ci_high']:+.2f}%], "
              f"n={x['n_prompts']}")
    print('Saved',dest/'robustness_bootstrap.csv')

if __name__=='__main__':main()
