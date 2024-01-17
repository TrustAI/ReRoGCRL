#!/bin/bash
# Get the command line argument
# attack_type=$1 # "contrastive_pgd", "contrastive_fgsm" "none", "uniform", "gaussian" "fgsm", "pgd"
# output_layer=$1 # 0,-1, -2, -3 -> final layer, first last layer, second last layer, third last layer 
if [ -z "$1" ]; then
    device=0
else
    device=$1 # 0, 1, 2
fi
env=$2 # FetchPush, FetchSlide, FetchPick, FetchReach
method=$3 # ddpg, gofar, simsr
attack_obj=$4 # obs, goal, both

# Print the value of the command line argument
echo "Argument 1: --device $device"
echo "Argument 2: --env $env"
echo "Argument 3: --method $method"
echo "Argument 4: --attack-obj $attack_obj"


# $env + DDPG + No attack 
for seed in $(seq 0 4); do
    python3 adversarial_attack.py --env $env --method $method  --attack-flag False --seed $seed --device $device
done
# if [ "$attack_type" = "contrastive_pgd" ]; then
# # # $env + DDPG + Contrastive Attack PGD 7
for seed in $(seq 0 4); do
    for epsilon in 0.1; do
        for pgd_steps in 10; do
            python3 adversarial_attack.py --env $env --method $method  --attack-type contrastive_pgd --attack-obj $attack_obj --pgd-steps $pgd_steps --epsilon $epsilon --seed $seed --device $device
        done
    done
done
# elif [ "$attack_type" = "contrastive_fgsm" ]; then
# # # $env + DDPG + Contrastive Attack PGD 7
for seed in $(seq 0 4); do
    for epsilon in 0.1; do
        python3 adversarial_attack.py --env $env --method $method  --attack-type contrastive_fgsm --attack-obj $attack_obj --epsilon $epsilon --seed $seed --device $device
    done
done
# elif [ "$attack_type" = "uniform" ] || [ "$attack_type" = "gaussian" ] || [ "$attack_type" = "fgsm" ] || [ "$attack_type" = "pgd" ]; then
# $env + DDPG + Uniform or Gaussian Attack
for attack_type in uniform gaussian fgsm pgd; do
for seed in $(seq 0 4); do
for epsilon in 0.1; do
    python3 adversarial_attack.py --env $env --method $method  --attack-type $attack_type --attack-obj $attack_obj --epsilon $epsilon --seed $seed --device $device
done
done
done
# elif [ "$attack_type" = "none" ]; then

# fi


