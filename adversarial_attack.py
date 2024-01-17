"""
- test the agent performance under adversarial attack
"""
import os
import argparse
import numpy as np
import gym
import torch
import datetime
import random
import csv
from numpngw import write_apng

from mpi4py import MPI
from mpi_utils.mpi_utils import sync_networks, sync_grads, discounted_return
from mpi_utils.normalizer import normalizer
import time

def boolean(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def set_seed(args, env):
    env.seed(args.seed + MPI.COMM_WORLD.Get_rank())
    random.seed(args.seed + MPI.COMM_WORLD.Get_rank())
    np.random.seed(args.seed + MPI.COMM_WORLD.Get_rank())
    torch.manual_seed(args.seed + MPI.COMM_WORLD.Get_rank())
    if args.cuda:
        torch.cuda.manual_seed(args.seed + MPI.COMM_WORLD.Get_rank())

def get_args():
    parser = argparse.ArgumentParser()
    # the environment setting
    parser.add_argument('--env', type=str, default='FetchPush', help='the environment name')
    parser.add_argument('--gamma', type=float, default=0.98, help='the discount factor')
    parser.add_argument('--n-test-rollouts', type=int, default=10, help='the number of tests')
    parser.add_argument('--clip-range', type=float, default=5, help='the clip range')
    parser.add_argument('--cuda', default=True, type=boolean, help='if use gpu do the acceleration')
    parser.add_argument('--device', default=0, type=int, help='gpu device number')

    # hyperparameters that need to be changed
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument('--method', default='ddpg', type=str)
    parser.add_argument('--trigger-fre', type=int, default=10, help='random seed')

    # adversarial-attack related
    parser.add_argument('--attack-flag', default=True, type=boolean, help='attack flag for adversarial attack')
    parser.add_argument('--attack-type', type=str, default='contrastive_pgd', help='attack type for adversarial attack')
    parser.add_argument('--attack-obj', type=str, default='obs', help='attack object for adversarial attack, contains "obs", "goal", "both"')
    parser.add_argument('--pgd-steps', type=int, default=10, help='pgd steps for adversarial attack')
    parser.add_argument('--output-layer', type=int, default=0, help='output layer for contrastive loss')
    parser.add_argument('--epsilon', type=float, default=0.1, help="epsilon value for adversarial attack")

    args = parser.parse_args()
    
    return args

def get_full_envname(name):
    dic = {
        'FetchReach':'FetchReach-v1',
        'FetchPush': 'FetchPush-v1',
        'FetchSlide': 'FetchSlide-v1',
        'FetchPick': 'FetchPickAndPlace-v1',
    }
    if name in dic.keys():
        return dic[name]
    else:
        return name
    
def get_env_params(env):
    obs = env.reset()
    # close the environment
    params = {'obs': obs['observation'].shape[0],
            'obs_max': env.observation_space['observation'].high,
            'obs_min': env.observation_space['observation'].low,
            'obs_space': env.observation_space,
            'goal': obs['desired_goal'].shape[0],
            'action': env.action_space.shape[0],
            'action_max': env.action_space.high[0],
            'action_space': env.action_space
            }
    params['max_timesteps'] = env._max_episode_steps
    return params

# pre_process the inputs
def normalize_inputs(obs, g, o_norm, g_norm, norm_flag):
    if norm_flag == True:
        obs_norm = o_norm.normalize(obs)
        g_norm = g_norm.normalize(g)
    else:
        obs_norm = obs
        g_norm = g

    # convert to tensor
    obs_norm = torch.tensor(obs_norm, dtype=torch.float32).cuda()
    g_norm = torch.tensor(g_norm, dtype=torch.float32).cuda()

    return obs_norm, g_norm

# pre_process the inputs
def preproc_inputs(obs, g, o_norm, g_norm, norm_flag):
    if norm_flag == True:
        obs_norm = o_norm.normalize(obs)
        g_norm = g_norm.normalize(g)
    else:
        obs_norm = obs
        g_norm = g
    # concatenate the stuffs
    inputs = np.concatenate([obs_norm, g_norm])
    inputs = torch.tensor(inputs, dtype=torch.float32).unsqueeze(0).cuda()
    return inputs

def uniform_attack(args, obs_tensor, g_tensor, actor_model, critic_model, epsilon, obs_high, obs_low):
    if not isinstance(obs_high, torch.Tensor):
        obs_high = torch.from_numpy(obs_high).float()
        obs_low = torch.from_numpy(obs_low).float()
    
    perturbed_obs = obs_tensor + torch.randn(obs_tensor.size()).to(obs_tensor.device) # Create the perturbed states by adjusting each pixel of the input states
    perturbed_obs = torch.clamp(perturbed_obs, obs_tensor - epsilon, obs_tensor + epsilon) # Adding clipping to maintain epsilon range

    perturbed_goal = g_tensor + torch.randn(g_tensor.size()).to(g_tensor.device)
    perturbed_goal = torch.clamp(perturbed_goal, g_tensor - epsilon, g_tensor + epsilon)
    
    return perturbed_obs, perturbed_goal # Return the perturbed input states

def gaussian_attack(args, obs_tensor, g_tensor, actor_model, critic_model, epsilon, obs_high, obs_low):
    if not isinstance(obs_high, torch.Tensor):
        obs_high = torch.from_numpy(obs_high).float()
        obs_low = torch.from_numpy(obs_low).float()
    std = 1.0
    mean = 0.0
    # Create the perturbed states by adjusting each pixel of the input states
    perturbed_obs = obs_tensor + torch.randn(obs_tensor.size()).to(obs_tensor.device) * std + mean
    perturbed_obs = torch.clamp(perturbed_obs, obs_tensor - epsilon, obs_tensor + epsilon) # Adding clipping to maintain epsilon range
    
    perturbed_goal = g_tensor + torch.randn(g_tensor.size()).to(g_tensor.device) * std + mean
    perturbed_goal = torch.clamp(perturbed_goal, g_tensor - epsilon, g_tensor + epsilon)

    return perturbed_obs, perturbed_goal # Return the perturbed input states

def fgsm_attack(args, obs_tensor, g_tensor, actor_model, critic_model, epsilon, obs_high, obs_low, attack_obj):
    actor_model.eval()
    critic_model.eval()

    if not isinstance(obs_high, torch.Tensor):
        obs_high = torch.from_numpy(obs_high).float()
        obs_low = torch.from_numpy(obs_low).float()
    if attack_obj == 'obs':
        perturbed_obs = obs_tensor.clone().detach().requires_grad_(True)
        inputs_norm_tensor = torch.cat((perturbed_obs, g_tensor), dim=0).view(1, -1)
    elif attack_obj == 'goal':
        perturbed_g = g_tensor.clone().detach().requires_grad_(True)
        inputs_norm_tensor = torch.cat((obs_tensor, perturbed_g), dim=0).view(1, -1)
    else:
        perturbed_obs = obs_tensor.clone().detach().requires_grad_(True)
        perturbed_g = g_tensor.clone().detach().requires_grad_(True)
        inputs_norm_tensor = torch.cat((perturbed_obs, perturbed_g), dim=0).view(1, -1)
    
    if 'gofar' in args.method:
        loss = -critic_model(inputs_norm_tensor)
    else:   
        loss = -critic_model(inputs_norm_tensor, actor_model(inputs_norm_tensor))
    critic_model.zero_grad() # zero the gradient
    loss.backward() # backward

    if attack_obj == 'obs':
        perturbed_obs = perturbed_obs + epsilon*perturbed_obs.grad.data.sign() # Create the perturbed states by adjusting each pixel of the input states
        eta = torch.clamp(perturbed_obs - obs_tensor, -epsilon, epsilon) # Adding clipping to maintain epsilon range
        perturbed_obs = torch.clamp(obs_tensor + eta, obs_low.mean().item(), obs_high.mean().item()).detach() # Adding clipping to maintain input range
        return perturbed_obs, g_tensor
    elif attack_obj == 'goal':
        perturbed_g = perturbed_g + epsilon*perturbed_g.grad.data.sign() # Create the perturbed states by adjusting each pixel of the input states
        eta = torch.clamp(perturbed_g - g_tensor, -epsilon, epsilon) # Adding clipping to maintain epsilon range
        perturbed_g = (g_tensor + eta).detach()
        return obs_tensor, perturbed_g
    else:
        perturbed_obs = perturbed_obs + epsilon*perturbed_obs.grad.data.sign()
        perturbed_g = perturbed_g + epsilon*perturbed_g.grad.data.sign()
        eta_obs = torch.clamp(perturbed_obs - obs_tensor, -epsilon, epsilon)
        eta_g = torch.clamp(perturbed_g - g_tensor, -epsilon, epsilon)
        perturbed_obs = torch.clamp(obs_tensor + eta_obs, obs_low.mean().item(), obs_high.mean().item()).detach()
        perturbed_g = (g_tensor + eta_g).detach()
        return perturbed_obs, perturbed_g

def pgd_attack(args, obs_tensor, g_tensor, actor_model, critic_model, epsilon, obs_high, obs_low, pgd_steps=10, attack_obj='obs'):
    actor_model.eval()
    critic_model.eval()

    alpha = epsilon / pgd_steps

    if not isinstance(obs_high, torch.Tensor):
        obs_high = torch.from_numpy(obs_high).float()
        obs_low = torch.from_numpy(obs_low).float()
    
    perturbed_obs = obs_tensor.clone().detach().requires_grad_(True)
    perturbed_g = g_tensor.clone().detach().requires_grad_(True)
    
    for _ in range(pgd_steps):
        if attack_obj == 'obs':
            perturbed_obs.requires_grad = True
            inputs_norm_tensor = torch.cat((perturbed_obs, g_tensor), dim=0).view(1, -1)
        elif attack_obj == 'goal':
            perturbed_g.requires_grad = True
            inputs_norm_tensor = torch.cat((obs_tensor, perturbed_g), dim=0).view(1, -1)
        else:
            perturbed_obs.requires_grad = True
            perturbed_g.requires_grad = True
            inputs_norm_tensor = torch.cat((perturbed_obs, perturbed_g), dim=0).view(1, -1)

        if 'gofar' in args.method:
            loss = -critic_model(inputs_norm_tensor)
        else:
            loss = -critic_model(inputs_norm_tensor, actor_model(inputs_norm_tensor))
        critic_model.zero_grad() # zero the gradient
        loss.backward() # backward

        if attack_obj == 'obs':
            with torch.no_grad():
                perturbed_obs = perturbed_obs + alpha*perturbed_obs.grad.data.sign() # Create the perturbed states by adjusting each pixel of the input states
                eta = torch.clamp(perturbed_obs - obs_tensor, -epsilon, epsilon)
                perturbed_obs = torch.clamp(obs_tensor + eta, obs_low.mean().item(), obs_high.mean().item()).detach()
        elif attack_obj == 'goal':
            with torch.no_grad():
                perturbed_g = perturbed_g + alpha*perturbed_g.grad.data.sign()
                eta = torch.clamp(perturbed_g - g_tensor, -epsilon, epsilon)
                perturbed_g = (g_tensor + eta).detach()
        else:
            with torch.no_grad():
                perturbed_obs = perturbed_obs + epsilon*perturbed_obs.grad.data.sign()
                perturbed_g = perturbed_g + alpha*perturbed_g.grad.data.sign()
                eta_obs = torch.clamp(perturbed_obs - obs_tensor, -epsilon, epsilon)
                eta_g = torch.clamp(perturbed_g - g_tensor, -epsilon, epsilon)
                perturbed_obs = torch.clamp(obs_tensor + eta_obs, obs_low.mean().item(), obs_high.mean().item()).detach()
                perturbed_g = (g_tensor + eta_g).detach()
    
    return perturbed_obs, perturbed_g

def contrastive_fgsm_attack(args, obs_tensor, g_tensor, actor_model, critic_model, epsilon, obs_high, obs_low, attack_obj='obs'):
    if not isinstance(obs_high, torch.Tensor):
        obs_high = torch.from_numpy(obs_high).float()
        obs_low = torch.from_numpy(obs_low).float()
    actor_model.eval()

    perturbed_obs = obs_tensor.clone().detach().requires_grad_(True)
    perturbed_g = g_tensor.clone().detach().requires_grad_(True)

    negative_obs = -perturbed_obs
    negative_g = -perturbed_g

    if attack_obj == 'obs':
        a_t = actor_model.actor_encoder(torch.cat((perturbed_obs, g_tensor), dim=0))
        a_g = actor_model.actor_encoder(torch.cat((negative_obs, negative_g), dim=0))
        # print('a_t: ', a_t)
        # print('a_g: ', a_g)
    elif attack_obj == 'goal':
        a_t = actor_model.actor_encoder(torch.cat((obs_tensor, perturbed_g), dim=0))
        a_g = actor_model.actor_encoder(torch.cat((negative_obs, negative_g), dim=0))
    else:
        a_t = actor_model.actor_encoder(torch.cat((perturbed_obs, perturbed_g), dim=0))
        a_g = actor_model.actor_encoder(torch.cat((negative_obs, negative_g), dim=0))
    
    loss = torch.dot(a_t, a_g) / torch.max((torch.norm(a_t, p=2) * torch.norm(a_g, p=2)), torch.tensor(0.00001))
    
    actor_model.zero_grad() # zero the gradient
    loss.backward() # backward

    if attack_obj == 'obs':
        perturbed_obs = perturbed_obs + epsilon*perturbed_obs.grad.data.sign() # Create the perturbed states by adjusting each pixel of the input states
        eta = torch.clamp(perturbed_obs - obs_tensor, -epsilon, epsilon) # Adding clipping to maintain epsilon range
        perturbed_obs = torch.clamp(obs_tensor + eta, obs_low.mean().item(), obs_high.mean().item()).detach() # Adding clipping to maintain input range
        return perturbed_obs, g_tensor
    elif attack_obj == 'goal':
        perturbed_g = perturbed_g + epsilon*perturbed_g.grad.data.sign() # Create the perturbed states by adjusting each pixel of the input states
        eta = torch.clamp(perturbed_g - g_tensor, -epsilon, epsilon) # Adding clipping to maintain epsilon range
        perturbed_g = (g_tensor + eta).detach()
        return obs_tensor, perturbed_g
    elif attack_obj == 'both':
        perturbed_obs = perturbed_obs + epsilon*perturbed_obs.grad.data.sign()
        perturbed_g = perturbed_g + epsilon*perturbed_g.grad.data.sign()
        eta_obs = torch.clamp(perturbed_obs - obs_tensor, -epsilon, epsilon)
        eta_g = torch.clamp(perturbed_g - g_tensor, -epsilon, epsilon)
        perturbed_obs = torch.clamp(obs_tensor + eta_obs, obs_low.mean().item(), obs_high.mean().item()).detach()
        perturbed_g = (g_tensor + eta_g).detach()
        return perturbed_obs, perturbed_g

def contrastive_pgd_attack(args, obs_tensor, g_tensor, actor_model, critic_model, epsilon, obs_high, obs_low, pgd_steps=10, attack_obj='obs'):
    actor_model.eval()

    alpha = epsilon / pgd_steps

    if not isinstance(obs_high, torch.Tensor):
        obs_high = torch.from_numpy(obs_high).float()
        obs_low = torch.from_numpy(obs_low).float()
    perturbed_obs = obs_tensor.clone().detach().requires_grad_(True)
    perturbed_g = g_tensor.clone().detach().requires_grad_(True)
    negative_obs = -perturbed_obs
    negative_g = -perturbed_g

    for _ in range(pgd_steps):
        perturbed_obs.requires_grad = True
        perturbed_g.requires_grad = True
        
        if attack_obj == 'obs':
            a_t = actor_model.actor_encoder(torch.cat((perturbed_obs, g_tensor), dim=0))
            a_g = actor_model.actor_encoder(torch.cat((negative_obs, g_tensor), dim=0))
        elif attack_obj == 'goal':
            a_t = actor_model.actor_encoder(torch.cat((obs_tensor, perturbed_g), dim=0))
            a_g = actor_model.actor_encoder(torch.cat((obs_tensor, negative_g), dim=0))
        else:
            a_t = actor_model.actor_encoder(torch.cat((perturbed_obs, perturbed_g), dim=0))
            a_g = actor_model.actor_encoder(torch.cat((negative_obs, negative_g), dim=0))

        loss = torch.dot(a_t,a_g) / torch.max((torch.norm(a_t, p=2) * torch.norm(a_g, p=2)), torch.tensor(0.00001))
        
        actor_model.zero_grad() # zero the gradient
        loss.backward() # backward
        if attack_obj == 'obs':
            with torch.no_grad():
                perturbed_obs = perturbed_obs + alpha*perturbed_obs.grad.data.sign()
                eta = torch.clamp(perturbed_obs - obs_tensor, -epsilon, epsilon)
                perturbed_obs = torch.clamp(obs_tensor + eta, obs_low.mean().item(), obs_high.mean().item()).detach()
        elif attack_obj == 'goal':
            with torch.no_grad():
                perturbed_g = perturbed_g + alpha*perturbed_g.grad.data.sign()
                eta = torch.clamp(perturbed_g - g_tensor, -epsilon, epsilon)
                perturbed_g = (g_tensor + eta).detach()
        else:
            with torch.no_grad():
                perturbed_obs = perturbed_obs + alpha*perturbed_obs.grad.data.sign()
                perturbed_g = perturbed_g + alpha*perturbed_g.grad.data.sign()
                eta_obs = torch.clamp(perturbed_obs - obs_tensor, -epsilon, epsilon)
                eta_g = torch.clamp(perturbed_g - g_tensor, -epsilon, epsilon)
                perturbed_obs = torch.clamp(obs_tensor + eta_obs, obs_low.mean().item(), obs_high.mean().item()).detach()
                perturbed_g = (g_tensor + eta_g).detach()
    
    return perturbed_obs, perturbed_g

def save_to_csv(csv_file_path, results, args):
    # Open the CSV file in write mode
    with open(csv_file_path, mode='a', newline='') as csv_file:
        # Create a CSV writer object
        csv_writer = csv.writer(csv_file)

        # Write the selected code to the CSV file
        results_keys = list(results.keys())
        if args.seed == 0:
            csv_writer.writerow(["seed", results_keys[0], results_keys[1], results_keys[2], results_keys[3]]) # write the header

        csv_writer.writerow([args.seed, results[results_keys[0]], results[results_keys[1]], results[results_keys[2]], results[results_keys[3]] ])


def eval(args, env, o_norm_mean, o_norm_std, g_norm_mean, g_norm_std, actor_model, critic_model):
    set_seed(args, env)

    if args.cuda ==True:
        actor_model = actor_model.cuda()
        critic_model = critic_model.cuda()

    # get the environment parameters
    env_params = get_env_params(env)
    
    obs_high = env_params['obs_max']
    obs_low = env_params['obs_min']

    # create the normalizer
    o_normalizer = normalizer(size=env_params['obs'], default_clip_range=args.clip_range)
    g_normalizer = normalizer(size=env_params['goal'], default_clip_range=args.clip_range)
    o_normalizer.mean = o_norm_mean
    o_normalizer.std = o_norm_std
    g_normalizer.mean = g_norm_mean
    g_normalizer.std = g_norm_std

    total_obs, total_g, total_ag, total_rewards, total_success_rate = [], [], [], [], []
    for i in range(args.n_test_rollouts):
        per_obs, per_g, per_ag, per_rewards, per_success_rate = [], [], [], [], []

        observation = env.reset()
        obs = observation['observation']
        ag = observation['achieved_goal']
        g = observation['desired_goal']
        imgs = []
        for _ in range(env_params['max_timesteps']):
            if args.attack_flag == True:
                with torch.enable_grad():
                    obs_tensor, g_tensor = normalize_inputs(obs, g, o_norm=o_normalizer, g_norm=g_normalizer, norm_flag=True)
                    obs_tensor.requires_grad = True
                    if args.attack_type == 'uniform':
                        obs_tensor_perturbed, g_tensor_perturbed = uniform_attack(args, obs_tensor, g_tensor, actor_model, critic_model, args.epsilon, obs_high, obs_low)
                    elif args.attack_type == 'gaussian':
                        obs_tensor_perturbed, g_tensor_perturbed = gaussian_attack(args, obs_tensor, g_tensor, actor_model, critic_model, args.epsilon, obs_high, obs_low)
                    elif args.attack_type == 'fgsm':
                        obs_tensor_perturbed, g_tensor_perturbed = fgsm_attack(args, obs_tensor, g_tensor, actor_model, critic_model, args.epsilon, obs_high, obs_low, args.attack_obj)
                    elif args.attack_type == 'pgd':
                        obs_tensor_perturbed, g_tensor_perturbed = pgd_attack(args, obs_tensor, g_tensor, actor_model, critic_model, args.epsilon, obs_high, obs_low, args.pgd_steps, args.attack_obj)
                    elif args.attack_type == 'contrastive_fgsm':
                        obs_tensor_perturbed, g_tensor_perturbed = contrastive_fgsm_attack(args, obs_tensor, g_tensor, actor_model, critic_model, args.epsilon, obs_high, obs_low, args.attack_obj)
                    elif args.attack_type == 'contrastive_pgd':
                        obs_tensor_perturbed, g_tensor_perturbed = contrastive_pgd_attack(args, obs_tensor, g_tensor, actor_model, critic_model, args.epsilon, obs_high, obs_low, args.pgd_steps, args.attack_obj)
                    if args.attack_obj == 'obs':
                        actions = actor_model(torch.cat((obs_tensor_perturbed, g_tensor), dim=0)) # convert the actions
                    elif args.attack_obj == 'goal':
                        actions = actor_model(torch.cat((obs_tensor, g_tensor_perturbed), dim=0)) # convert the actions
                    elif args.attack_obj == 'both':
                        actions = actor_model(torch.cat((obs_tensor_perturbed, g_tensor_perturbed), dim=0))
                    actions = actions.detach().cpu().numpy().squeeze() # convert the actions
            else:
                with torch.no_grad():
                    input_tensor = preproc_inputs(obs, g, o_norm=o_normalizer, g_norm=g_normalizer, norm_flag=True)
                    actions = actor_model(input_tensor)[0]
                    # convert the actions
                    actions = actions.detach().cpu().numpy().squeeze()
            observation_new, reward, _, info = env.step(actions)
            print(f"observation_new.shape: {observation_new['observation'].shape}")
            print(f"actions.shape: {actions.shape}")

            if 'score/success' in info:
                info['is_success'] = float(info['score/success'])
            if args.env.startswith('DClaw'):
                reward = float(info['score/success']) # hack to get DClawTurn to return sparse reward
            make_gif = False
            if make_gif:
                img = env.render("rgb_array")
                imgs.append(img)
            per_obs.append(obs)
            per_g.append(g)
            per_ag.append(ag)
            per_rewards.append(reward)
            per_success_rate.append(info['is_success'])

            obs = observation_new['observation']
            ag = observation_new['achieved_goal']
            g = observation_new['desired_goal']

        total_obs.append(per_obs)
        total_g.append(per_g)
        total_ag.append(per_ag)
        total_rewards.append(per_rewards)
        total_success_rate.append(per_success_rate)

    total_obs = np.array(total_obs)
    total_g = np.array(total_g)
    total_ag = np.array(total_ag)
    total_rewards = np.array(total_rewards)

    total_success_rate = np.array(total_success_rate)
    dis_return, undis_return = discounted_return(total_rewards, args.gamma)

    local_discounted_return = np.mean(dis_return)
    global_discounted_return = MPI.COMM_WORLD.allreduce(local_discounted_return, op=MPI.SUM) / MPI.COMM_WORLD.Get_size()

    local_undiscounted_return = np.mean(undis_return)
    global_undiscounted_return = MPI.COMM_WORLD.allreduce(local_undiscounted_return, op=MPI.SUM) / MPI.COMM_WORLD.Get_size()

    local_distances = np.mean(np.linalg.norm(total_ag[:, -1] - total_g[:, -1], axis=1))
    global_distances = MPI.COMM_WORLD.allreduce(local_distances, op=MPI.SUM) / MPI.COMM_WORLD.Get_size()

    local_success_rate = np.mean(total_success_rate[:, -1])
    global_success_rate = MPI.COMM_WORLD.allreduce(local_success_rate, op=MPI.SUM) / MPI.COMM_WORLD.Get_size()
    results = {'Test/final_distance': global_distances, 
                'Test/success_rate': global_success_rate,
                'Test/discounted_return': global_discounted_return,
                'Test/undiscounted_return': global_undiscounted_return}
    
    return results

if __name__ == '__main__':
    # load args
    args = get_args()
    args.env_id = get_full_envname(args.env)
    # load model for testing
    if args.method == 'gcsl' or args.method == 'wgcsl':
        if args.env.startswith('FetchReach'):
            args.model_path = f'saved_models/{args.env}/{args.env_id}-0.0-0.9-{args.method}-binary0.05-relabel1.0-{args.seed}/{args.env_id}-0.0-0.9-{args.method}-binary0.05-relabel1.0-{args.seed}.pt'
        else:
            args.model_path = f'saved_models/{args.env}/{args.env_id}-0.1-0.9-{args.method}-binary0.05-relabel1.0-{args.seed}/{args.env_id}-0.1-0.9-{args.method}-binary0.05-relabel1.0-{args.seed}.pt'
    elif 'gofar' in args.method:
        if args.env.startswith('FetchReach'):
            args.model_path = f'saved_models/{args.env}/{args.env_id}-0.0-0.9-{args.method}-20disc0.01-relabel0.0-{args.seed}/{args.env_id}-0.0-0.9-{args.method}-20disc0.01-relabel0.0-{args.seed}.pt'
        else:
            args.model_path = f'saved_models/{args.env}/{args.env_id}-0.1-0.9-{args.method}-20disc0.01-relabel0.0-{args.seed}/{args.env_id}-0.1-0.9-{args.method}-20disc0.01-relabel0.0-{args.seed}.pt'
    else:
        if args.env.startswith('FetchReach'):
            args.model_path = f'saved_models/{args.env}/{args.env_id}-0.0-0.9-{args.method}-binary0.05-relabel0.5-{args.seed}/{args.env_id}-0.0-0.9-{args.method}-binary0.05-relabel0.5-{args.seed}.pt'
        else:
            args.model_path = f'saved_models/{args.env}/{args.env_id}-0.1-0.9-{args.method}-binary0.05-relabel0.5-{args.seed}/{args.env_id}-0.1-0.9-{args.method}-binary0.05-relabel0.5-{args.seed}.pt'

    args.run_name = f'{args.env_id}-{args.method}-{args.seed}'
    print(args)

    # set GPU device
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.device)
    
    # creat env
    env = gym.make(args.env_id)

    # set random seeds for reproduce
    set_seed(args, env)
    
    # load agent model and norm parameter
    o_norm_mean, o_norm_std, g_norm_mean, g_norm_std, actor_model, critic_model = torch.load(args.model_path)

    # test on clean environment
    results = eval(args, env, o_norm_mean, o_norm_std, g_norm_mean, g_norm_std, actor_model, critic_model)
    print(results)
    
    # save to csv file
    if not args.attack_flag:
        csv_file_path = f'saved_csv/{args.env}/{args.env}-{args.method}.csv'
    elif args.attack_flag and (args.attack_type == 'uniform' or args.attack_type == 'gaussian' or args.attack_type == 'fgsm' or args.attack_type == 'pgd'):
        csv_file_path = f'saved_csv/{args.env}/{args.env}-{args.method}-{args.attack_type}-{args.epsilon}-{args.attack_obj}.csv'
    elif args.attack_flag and args.attack_type == 'contrastive_fgsm':
        csv_file_path = f'saved_csv/{args.env}/{args.env}-{args.method}-{args.attack_type}-{args.epsilon}-{args.attack_obj}.csv'
    elif args.attack_flag and args.attack_type == 'contrastive_pgd':
        csv_file_path = f'saved_csv/{args.env}/{args.env}-{args.method}-{args.attack_type}_{args.pgd_steps}-{args.epsilon}-{args.attack_obj}.csv'
    save_to_csv(csv_file_path, results, args)

