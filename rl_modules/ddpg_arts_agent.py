import torch
import torch.nn as nn
import os
from datetime import datetime
import numpy as np
from mpi4py import MPI
from mpi_utils.mpi_utils import sync_networks, sync_grads
from rl_modules.base_agent import BaseAgent
from rl_modules.replay_buffer import replay_buffer
from rl_modules.models import actor, critic, ag_actor
from mpi_utils.normalizer import normalizer
from her_modules.her import her_sampler
from rl_modules.transition_model import make_transition_model
import wandb
    
class SimSR_actor(nn.Module):
    """
    SimSR
    """

    def __init__(self, obs_shape, z_dim, batch_size, actor, actor_target, output_type="continuous"):
        super(SimSR_actor, self).__init__()
        self.batch_size = batch_size

        self.encoder = actor.actor_encoder

        self.encoder_target = actor_target.actor_encoder

        self.W = nn.Parameter(torch.rand(z_dim, z_dim))
        self.output_type = output_type

    def encode(self, x, detach=False, ema=False):
        """
        Encoder: z_t = e(x_t)
        :param x: x_t, x y coordinates
        :return: z_t, value in r2
        """
        if ema:
            with torch.no_grad():
                z_out = self.encoder_target(x)
        else:
            z_out = self.encoder(x)

        if detach:
            z_out = z_out.detach()
        return z_out

"""
ddpg with HER (MPI-version)

"""
class ArtsAgent(BaseAgent):
    def __init__(self, args, env, env_params):
        super().__init__(args, env, env_params) 

        self.discount = 0.99 # discount factor for similarity
        self.epoch = 0 # the total number of timesteps

        # create the network
        self.actor_network = actor(env_params)
        self.critic_network = critic(env_params)
        # sync the networks across the cpus
        sync_networks(self.actor_network)
        sync_networks(self.critic_network)
        # build up the target network
        self.actor_target_network = actor(env_params)
        self.critic_target_network = critic(env_params)
        # load the weights into the target networks
        self.actor_target_network.load_state_dict(self.actor_network.state_dict())
        self.critic_target_network.load_state_dict(self.critic_network.state_dict())
        #define the transition model
        self.transition_model = make_transition_model(self.args.transition_model_type, self.args.encoder_feature_dim, env_params['action'], layer_width=256)
        self.SimSR_actor = SimSR_actor(obs_shape=env_params['obs'], z_dim=self.args.encoder_feature_dim, batch_size=128, actor=self.actor_network, actor_target=self.actor_target_network)

        # if use gpu
        if self.args.cuda:
            self.actor_network.cuda()
            self.critic_network.cuda()
            self.actor_target_network.cuda()
            self.critic_target_network.cuda()
            self.transition_model.cuda()
        # create the optimizer
        self.actor_optim = torch.optim.Adam(self.actor_network.parameters(), lr=self.args.lr_actor)
        self.critic_optim = torch.optim.Adam(self.critic_network.parameters(), lr=self.args.lr_critic)
        decoder_weight_lambda = 0.0000001
        self.transition_optim = torch.optim.Adam(self.transition_model.parameters(), lr=self.args.encoder_lr, weight_decay=decoder_weight_lambda)
        self.encoder_optim = torch.optim.Adam(self.actor_network.actor_encoder.parameters(), lr=self.args.encoder_lr)
    
    # this function will choose action for the agent and do the exploration
    def _stochastic_actions(self, input_tensor):
        pi = self.actor_network(input_tensor)[0]
        action = pi.cpu().numpy().squeeze()
        # add the gaussian
        action += self.args.noise_eps * self.env_params['action_max'] * np.random.randn(*action.shape)
        action = np.clip(action, -self.env_params['action_max'], self.env_params['action_max'])
        random_actions = np.random.uniform(low=-self.env_params['action_max'], high=self.env_params['action_max'], \
                                            size=self.env_params['action'])
        # choose if use the random actions
        action += np.random.binomial(1, self.args.random_eps, 1)[0] * (random_actions - action)
        return action
    
    def _deterministic_action(self, input_tensor):
        action = self.actor_network(input_tensor)
        return action
    
    def _update_transition_model(self, inputs_norm_tensor, inputs_next_norm_tensor, actions_tensor, r_tensor):
        h = self.actor_network.actor_encoder(inputs_norm_tensor)
        pred_next_latent_mu, pred_next_latent_sigma = self.transition_model(torch.cat([h, actions_tensor], dim=1))
        if pred_next_latent_sigma is None:
            pred_next_latent_sigma = torch.ones_like(pred_next_latent_mu)
        
        next_h = self.actor_network.actor_encoder(inputs_next_norm_tensor)
        diff = (pred_next_latent_mu - next_h.detach()) / pred_next_latent_sigma
        loss = torch.mean(0.5 * diff.pow(2) +
                          torch.log(pred_next_latent_sigma))
        return loss
    
    def _update_actor_encoder(self, inputs_norm_tensor, obs_norm_tensor, g_norm_tensor, inputs_next_norm_tensor, actions_tensor, r_tensor):
        
        z_a = self.SimSR_actor.encode(inputs_norm_tensor)

        with torch.no_grad():
            z_a_tar = self.SimSR_actor.encode(inputs_norm_tensor, ema=True)
            pred_a = self.transition_model.sample_prediction(
                torch.cat([z_a_tar, actions_tensor], dim=1))

        def compute_dis(fetures_a, features_b):
            # features have been normalized
            similarity_matrix = torch.matmul(fetures_a, features_b.T)
            dis = 1 - similarity_matrix
            return dis
        
        r_diff = torch.abs(r_tensor.T - r_tensor)
        next_diff = compute_dis(pred_a, pred_a)
        z_diff = compute_dis(z_a, z_a)
        
        # calculate the robust loss term
        obs_norm_tensor_perturb = self._contrastive_fgsm_attack_train(obs_norm_tensor, g_norm_tensor, self.SimSR_actor, epsilon=0.1, attack_obj='obs')
        s1_t = self.SimSR_actor.encode(torch.cat((obs_norm_tensor, g_norm_tensor), dim=-1))
        s1_g = self.SimSR_actor.encode(torch.cat((obs_norm_tensor_perturb, g_norm_tensor), dim=-1))
        L_s1 = torch.dot(s1_t.view(-1), s1_g.view(-1)) / torch.max((torch.norm(s1_t, p=2) * torch.norm(s1_g, p=2)), torch.tensor(0.00001))
        delta_s1 = torch.norm(s1_t - s1_g, p=2)
        # obs_norm_tensor_shuffled = obs_norm_tensor[torch.randperm(obs_norm_tensor.size()[0])].clone()
        obs_norm_tensor_shuffled = inputs_next_norm_tensor[:,:25]
        obs_norm_tensor_shuffled_perturb = self._contrastive_fgsm_attack_train(obs_norm_tensor_shuffled, g_norm_tensor, self.SimSR_actor, epsilon=0.1, attack_obj='obs')
        s2_t = self.SimSR_actor.encode(torch.cat((obs_norm_tensor_shuffled, g_norm_tensor), dim=-1))
        s2_g = self.SimSR_actor.encode(torch.cat((obs_norm_tensor_shuffled_perturb, g_norm_tensor), dim=-1))
        L_s2 = torch.dot(s2_t.view(-1), s2_g.view(-1)) / torch.max((torch.norm(s2_t, p=2) * torch.norm(s2_g, p=2)), torch.tensor(0.00001))
        delta_s2 = torch.norm(s2_t - s2_g, p=2)

        beta = 10000
        robust_loss = beta * abs(L_s1/delta_s1 - L_s2/delta_s2)
        bisimilarity = robust_loss + self.discount * next_diff
        loss = torch.nn.HuberLoss()(z_diff, bisimilarity.detach())
        
        return loss, robust_loss, r_diff.mean()
    
    def _contrastive_fgsm_attack_train(self, obs_tensor, g_tensor, actor_model, epsilon, attack_obj):
        actor_model.eval()

        perturbed_obs = obs_tensor.clone().detach().requires_grad_(True)
        perturbed_g = g_tensor.clone().detach().requires_grad_(True)

        # random_obs = torch.rand(perturbed_obs.shape).to(perturbed_obs.device) * (1 - (-1)) + (-1) # generate uniform random noise
        negative_obs = -perturbed_obs
        negative_g = -perturbed_g

        if attack_obj == 'obs':
            a_t = actor_model.encoder(torch.cat((perturbed_obs, g_tensor), dim=-1))
            a_g = actor_model.encoder(torch.cat((negative_obs, g_tensor), dim=-1))
        elif attack_obj == 'goal':
            a_t = actor_model.encoder(torch.cat((obs_tensor, perturbed_g), dim=-1))
            a_g = actor_model.encoder(torch.cat((obs_tensor, negative_g), dim=-1))
        else:
            a_t = actor_model.encoder(torch.cat((perturbed_obs, perturbed_g), dim=-1))
            a_g = actor_model.encoder(torch.cat((negative_obs, negative_g), dim=-1))

        loss = torch.dot(a_t.view(-1),a_g.view(-1)) / torch.max((torch.norm(a_t, p=2) * torch.norm(a_g, p=2)), torch.tensor(0.00001))
        actor_model.zero_grad() # zero the gradient
        loss.backward() # backward

        if attack_obj == 'obs':
            perturbed_obs = perturbed_obs + epsilon*perturbed_obs.grad.data.sign() # Create the perturbed states by adjusting each pixel of the input states
            eta = torch.clamp(perturbed_obs - obs_tensor, -epsilon, epsilon) # Adding clipping to maintain epsilon range
            perturbed_obs = (obs_tensor + eta).detach() # Adding clipping to maintain input range
            return perturbed_obs
        elif attack_obj == 'goal':
            perturbed_g = perturbed_g + epsilon*perturbed_g.grad.data.sign() # Create the perturbed states by adjusting each pixel of the input states
            eta = torch.clamp(perturbed_g - g_tensor, -epsilon, epsilon) # Adding clipping to maintain epsilon range
            perturbed_g = (g_tensor + eta).detach()
            return perturbed_g

    # update the network
    def _update_network(self, future_p=None, epoch=0):
        # sample the episodes
        sample_batch = self.sample_batch(future_p=future_p)
        transitions = sample_batch['transitions']
        
        # start to do the update
        obs_norm = self.o_norm.normalize(transitions['obs'])
        g_norm = self.g_norm.normalize(transitions['g'])
        inputs_norm = np.concatenate([obs_norm, g_norm], axis=1)
        obs_next_norm = self.o_norm.normalize(transitions['obs_next'])
        g_next_norm = self.g_norm.normalize(transitions['g_next'])
        inputs_next_norm = np.concatenate([obs_next_norm, g_next_norm], axis=1)
        # transfer them into the tensor
        obs_norm_tensor = torch.tensor(obs_norm, dtype=torch.float32)
        g_norm_tensor = torch.tensor(g_norm, dtype=torch.float32)
        inputs_norm_tensor = torch.tensor(inputs_norm, dtype=torch.float32)
        inputs_next_norm_tensor = torch.tensor(inputs_next_norm, dtype=torch.float32)
        actions_tensor = torch.tensor(transitions['actions'], dtype=torch.float32)
        r_tensor = torch.tensor(transitions['r'], dtype=torch.float32)
        if self.args.cuda:
            obs_norm_tensor = obs_norm_tensor.cuda()
            g_norm_tensor = g_norm_tensor.cuda()
            inputs_norm_tensor = inputs_norm_tensor.cuda()
            inputs_next_norm_tensor = inputs_next_norm_tensor.cuda()
            actions_tensor = actions_tensor.cuda()
            r_tensor = r_tensor.cuda()

        # update the transition model and encoder
        transition_loss = self._update_transition_model(inputs_norm_tensor, inputs_next_norm_tensor, actions_tensor, r_tensor)
        encoder_loss, robust_loss, r_diff = self._update_actor_encoder(inputs_norm_tensor, obs_norm_tensor, g_norm_tensor, inputs_next_norm_tensor, actions_tensor, r_tensor)
        total_loss = encoder_loss + transition_loss
        self.encoder_optim.zero_grad()
        self.transition_optim.zero_grad()
        total_loss.backward()
        
        wandb.log({'Train/bisimilarity_loss': encoder_loss.item()}, step=epoch)
        wandb.log({'Train/robust_loss': robust_loss.item()}, step=epoch)
        wandb.log({'Train/transition_loss': transition_loss.item()}, step=epoch)
        wandb.log({'Train/r_diff': r_diff.item()}, step=epoch)

        # calculate the target Q value function
        with torch.no_grad():
            actions_next = self.actor_target_network(inputs_next_norm_tensor)
            q_next_value = self.critic_target_network(inputs_next_norm_tensor, actions_next)
            q_next_value = q_next_value.detach()
            target_q_value = r_tensor + self.args.gamma * q_next_value
            target_q_value = target_q_value.detach()
            # clip the q value
            clip_return = 1 / (1 - self.args.gamma)
            target_q_value = torch.clamp(target_q_value, -clip_return, 0)
        # the q loss
        real_q_value = self.critic_network(inputs_norm_tensor, actions_tensor)
        critic_loss = (target_q_value - real_q_value).pow(2).mean()

        # update the critic_network
        self.critic_optim.zero_grad()
        critic_loss.backward()
        sync_grads(self.critic_network)
        self.critic_optim.step()

        # the actor loss
        actions_real = self.actor_network(inputs_norm_tensor, detach_encoder=True)
        actor_loss = -self.critic_network(inputs_norm_tensor, actions_real).mean()
        actor_loss += self.args.action_l2 * (actions_real / self.env_params['action_max']).pow(2).mean()

        # start to update the network
        self.actor_optim.zero_grad()
        actor_loss.backward()
        sync_grads(self.actor_network)
        self.actor_optim.step()