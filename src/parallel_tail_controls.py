"""Compute only distant queued independent controls on spare CPU cores.

This does not add configurations or change the frozen experiment. The main
runner later reuses these completed fits through its ordinary identity check.
Never run this helper when the main queue has already reached these targets.
"""
import json
import protocol as p
import run_study as r
def main():
    registry=json.loads((p.ROOT/'fit_registry.json').read_text())
    names=['family_concentrated','family_diverse','control_1500_raw_time_cnn_transformer','control_1500_raw_time_full']
    jobs=[(name,registry[name],seed) for name in names for seed in p.LEARNING['seeds']]
    for name,cfg,seed in jobs:
        folder=p.ROOT/f'fits/{name}/seed_{seed}'
        if (folder/'last.pt').exists() or (folder/'complete.json').exists():raise RuntimeError('A target was already started; do not duplicate workers.')
    r.run_jobs(jobs,4)
if __name__=='__main__':main()
