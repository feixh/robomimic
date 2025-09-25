
## A few notes on dependencies
1. robomimic requires numpy version lower than 2.0
2. To roll out trained policies, robomimic requires robosuite with a version that is older than the latest (1.5). However, a too old robosuite version has issues with MuJoCo (hard to install, though I believe one should be able to eventually install it), and as such robosuite 1.4.0 is probably the easiest one to start with.
3. To train models with robomimic, it's better to use robosuite 1.5.1 ... otherwise there are some compatibility issues ... 


After installing all the dependencies and successfully running `run_policy.ipynb`, I captured a snapshot of all the current dependencies using `uv pip freeze > requirements-xiaohfei-mac.txt`. So we know exactly which version is needed for each dependency.


## Data
Download datasets: Follow [this](https://robomimic.github.io/docs/datasets/robomimic_v0.1.html#method-1-using-download-datasets-py-recommended)

```bash
python download_datasets.py --tasks sim --dataset_types ph --hdf5_types low_dim --dry_run
```

- The simulation datasets only have "low-dim" and "raw" type of data available. To get the "image" type observation, we probably need to run a conversion script.



## Commands


```bash

# Train a diffusion policy:
python robomimic/scripts/train.py --config robomimic/exps/templates/diffusion_policy.json --dataset ../robomimic-data/can/ph/low_dim_v15.hdf5

# Run the trained policy
python robomimic/scripts/run_trained_agent.py \
--agent /Users/xiaohfei/workspace/rl-research/robomimic/logs/diffusion_policy_trained_models/test/20250924221139/last.pth \
--n_rollouts 10 \
--seed 42


```



## Glossary
- "low-dim" means the ground-truth object poses are used as the observation whereas "image" means the observed images are used as the observation instead.
- ph: proficient-human
- mh: multi-human
- mg: machine-generated



## TODO

09/24
- Evaluate the trained policy
- Dive deep into the training code
    - Are the configs specified in the JSON file really being used? The `BaseConfig` class looks a bit odd.
- Create a docker for training on GPU instances?