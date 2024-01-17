# [AAAI 2024] Representation-Based Robustness in Goal-Conditioned Reinforcement Learning

[![arxiv](https://img.shields.io/badge/arXiv-2312.07392-%23B31C1B?style=flat)](https://arxiv.org/pdf/2312.07392.pdf)
[![Github Page - Up](https://img.shields.io/badge/Github_Page-Up-2ea44f)](https://github.com/WilliamWu96/contrastiveRL?tab=readme-ov-file)
<!-- [![YouTube](https://img.shields.io/youtube/views/d_-ZYJhgGIk?label=YouTube&style=flat)]() -->


[Xiangyu Yin](https://www.linkedin.com/in/xiangyu-yin-7b636b190/)<sup>1</sup>, [Sihao Wu](https://williamwu96.github.io/)<sup>1</sup>, [Jiaxu Liu](https://www.linkedin.com/in/jiaxu-liu-a000b619a/?originalSubdomain=uk)<sup>1</sup>, [Meng Fang](https://mengf1.github.io/)<sup>1</sup>, [Xingyu Zhao](https://www.xzhao.me/)<sup>2</sup>, [Xiaowei Huang](https://cgi.csc.liv.ac.uk/~xiaowei/)<sup>1</sup>, [Wenjie Ruan](https://scholar.google.com/citations?user=VTASFGEAAAAJ&hl=en)<sup>1</sup>

<sup>1</sup>Department of Computer Science, University of Liverpool,
<sup>2</sup>WMG, University of Warwick

This is a PyTorch implementation of our paper [Representation-Based Robustness in Goal-Conditioned Reinforcement Learning](https://arxiv.org/pdf/2312.07392.pdf); this code can be used to reproduce Section Experiments and Appendix of the paper. 

We evaluate our method using four robot manipulation tasks, namely FetchPush, FetchReach, FetchSlide, and FetchPick as below.

| <img src="media/FetchPush-ddpg.png" width="200" height="180"> | <img src="media/FetchPickAndPlace-ddpg.png" width="200" height="180"> | <img src="media/FetchReach-ddpg.png" width="200" height="180"> | <img src="media/FetchSlide-ddpg.png" width="200" height="180"> |
|:---:|:---:|:---:|:---:|
| FetchPush | FetchPickAndPlace | FetchReach | FetchSlide |

## SetUp

1. Create conda environment and activate it:
     ```
     conda env create -f environment.yml
     conda activate ReRoGCRL
     pip install torch==1.13.1 gym==0.15.7
     ```
3. Download the [offline dataset](https://drive.google.com/file/d/124crfR2zcJcQxo5BpYHwRZHZZej9gcpU/view?usp=sharing) and place ```/offline_data``` in the project root directory.

## Experiments
We provide commands for reproducing the various attack methods (Table 1), the defensive performance (Table 3). 

1. Train the 3 algorithms as our baselines for GCRL (DDPG, GCSL, GoFar) and save the models:
```
mpirun -np 1 python3 train.py --env $env --method $method --device $device --seed $seed
```
| Flags and Parameters  | Description |
| ------------- | ------------- |
| ``--env $ENV``  | tasks: ```FetchReach, FetchPush, FetchPick, FetchSlide```|
| ``--method $METHOD``  | algorithms: ```ddpg, gcsl, gofar```|


2. Run various attack methods in GCRL for all the baselines to get Table 1.
```
sh scripts/adversarial_attack.sh $device $env $method $attack_obj
```
| Flags and Parameters  | Description |
| ------------- | ------------- |
| ``$env``  | tasks: ```FetchReach, FetchPush, FetchPick, FetchSlide```|
| ``$method``  | algorithms: ```ddpg, gcsl, gofar```|
| ``$attack_obj``  | attack objects: ```obs, goal, both```|

3. To run the defensive performance (Table 3), we first train the defensive methods in all environments and save the models. 
```
sh scripts/trainning.sh $env $device $method
```
| Flags and Parameters  | Description |
| ------------- | ------------- |
| ``$env``  | tasks: ```FetchReach, FetchPush, FetchPick, FetchSlide```|
| ``$method``  | algorithms: ```ddpg_simsr, ddpg_aug, ddpg_arts, gofar_simsr, gofar_aug, gofar_arts```|

4. Run various attack methods in GCRL for defensive methods to get Table 3.
```
sh scripts/adversarial_attack.sh $device $env $method $attack_obj
```
| Flags and Parameters  | Description |
| ------------- | ------------- |
| ``$env``  | tasks: ```FetchReach, FetchPush, FetchPick, FetchSlide```|
| ``$method``  | algorithms: ```ddpg_simsr, ddpg_aug, ddpg_arts, gofar_simsr, gofar_aug, gofar_arts```|
| ``$attack_obj``  | attack objects: ```obs, goal, both```|
## Acknowledgement:
We borrowed some code from the following repositories:
- [GoFAR](https://github.com/JasonMa2016/GoFAR)
- [SimSR](https://github.com/bit1029public/SimSR)
