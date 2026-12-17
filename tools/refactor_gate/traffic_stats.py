"""Whole-launch HTTP distance distributions against a shared SGLang reference."""
import itertools
import statistics
from gate import distance, traffic_cases


def compare(upstreams, bases, candidates, view, exclusions=()):
    if len(upstreams)<2 or len(bases)<4 or len(candidates)!=len(bases):
        raise ValueError('HTTP distributions need two upstream and four native launches per side')
    count=len(bases); total=count*2
    coverage=None; rows=[]
    for recording in [*upstreams,*bases,*candidates]:
        refs,_=traffic_cases(recording,recording,coverage)
        coverage=refs.keys(); rows.append(refs)
    references=rows[:len(upstreams)]; launches=rows[len(upstreams):]
    values={}; errors={}
    for name in coverage:
        # Request/validation errors are not numerical nondeterminism.
        errors[name]=sum(not r[name]['ok'] for r in launches[count:])>sum(not r[name]['ok'] for r in launches[:count])
        values[name]=[]
        for run in launches:
            distances=[distance(view(run[name]['result']),view(ref[name]['result'])) for ref in references]
            values[name].append(tuple(statistics.median(d[j] for d in distances) for j in range(2)))
    scales={name:[max(v[j] for v in rows) or 1. for j in range(2)] for name,rows in values.items()}
    def scores(base_ids):
        base_ids=set(base_ids); candidate_ids=set(range(total))-base_ids
        return {name:max((statistics.mean(rows[i][j] for i in candidate_ids)-
                          statistics.mean(rows[i][j] for i in base_ids))/scales[name][j] for j in range(2))
                for name,rows in values.items() if name not in exclusions}
    observed=scores(range(count))
    null=[max(scores(ids).values(),default=0.) for ids in itertools.combinations(range(total),count)]
    details={}
    for name,rows in values.items():
        statistic=observed.get(name,0.)
        probability=sum(v>=statistic for v in null)/len(null)
        passed=not errors[name] and not(statistic>0 and probability<=.05)
        details[name]=dict(base_distances=rows[:count],candidate_distances=rows[count:],
            new_request_error=errors[name],upstream_exclusion=name in exclusions,
            adjusted_p=probability,permutations=len(null),alpha=.05,
            informative=statistic>0 and probability>.05,passed=passed)
    return all(v['passed'] for v in details.values()),details
