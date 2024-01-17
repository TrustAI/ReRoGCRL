import torch
import torch.nn as nn
import torch.nn.functional as F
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
    
"""
ddpg with HER (MPI-version)

"""
class BisimAgent(BaseAgent):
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
        self.transition_model = make_transition_model(self.args.transition_model_type, self.args.encoder_feature_dim, env_params['action'])

        self.reward_decoder = nn.Sequential(
            nn.Linear(self.args.encoder_feature_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 1))

        # if use gpu
        if self.args.cuda:
            self.actor_network.cuda()
            self.critic_network.cuda()
            self.actor_target_network.cuda()
            self.critic_target_network.cuda()
            self.transition_model.cuda()
            self.reward_decoder.cuda()

        # create the optimizer
        self.actor_optim = torch.optim.Adam(self.actor_network.parameters(), lr=self.args.lr_actor)
        self.critic_optim = torch.optim.Adam(self.critic_network.parameters(), lr=self.args.lr_critic)
        decoder_weight_lambda = 0.0000001
        self.transition_optim = torch.optim.Adam(self.transition_model.parameters(), lr=self.args.encoder_lr, weight_decay=decoder_weight_lambda)
        # self.encoder_optim = torch.optim.Adam(self.critic_network.critic_encoder.parameters(), lr=self.args.encoder_lr)
        self.encoder_optim = torch.optim.Adam(self.actor_network.actor_encoder.parameters(), lr=self.args.encoder_lr)

        
    
    # this function will choose action for the agent and do the exploration
    def _stochastic_actions(self, input_tensor):
        pi = self.actor_network(input_tensor)[0]
        action = pi.cpu().numpy().squeeze()
        # add the gaussian
        action += self.args.noise_eps * self.env_params['action_max'] * np.random.randn(*action.shape)
        action = np.clip(action, -self.env_params['action_max'], self.env_params['action_max'])
        # random actions...
        random_actions = np.random.uniform(low=-self.env_params['action_max'], high=self.env_params['action_max'], \
                                            size=self.env_params['action'])
        # choose if use the random actions
        action += np.random.binomial(1, self.args.random_eps, 1)[0] * (random_actions - action)
        return action
    
    def _deterministic_action(self, input_tensor):
        action = self.actor_network(input_tensor)
        return action
    
    def _update_transition_reward_model(self, inputs_norm_tensor, inputs_next_norm_tensor, actions_tensor, r_tensor):
        h = self.actor_network.actor_encoder(inputs_norm_tensor)
        pred_next_latent_mu, pred_next_latent_sigma = self.transition_model(torch.cat([h, actions_tensor], dim=1))
        if pred_next_latent_sigma is None:
            pred_next_latent_sigma = torch.ones_like(pred_next_latent_mu)

        next_h = self.actor_network.actor_encoder(inputs_next_norm_tensor)
        diff = (pred_next_latent_mu - next_h.detach()) / pred_next_latent_sigma
        loss = torch.mean(0.5 * diff.pow(2) + torch.log(pred_next_latent_sigma))

        pred_next_latent = self.transition_model.sample_prediction(torch.cat([h, actions_tensor], dim=1))
        pred_next_reward = self.reward_decoder(pred_next_latent)
        reward_loss = F.mse_loss(pred_next_reward, r_tensor)
        total_loss = loss + reward_loss
        return total_loss
    
    def _update_actor_encoder(self, inputs_norm_tensor, inputs_next_norm_tensor, actions_tensor, r_tensor):
        h = self.actor_network.actor_encoder(inputs_norm_tensor)            

        # Sample random states across episodes at random
        batch_size = inputs_norm_tensor.size(0)
        perm = np.random.permutation(batch_size)
        h2 = h[perm]

        with torch.no_grad():
            pred_next_latent_mu1, pred_next_latent_sigma1 = self.transition_model(torch.cat([h, actions_tensor], dim=1))
            reward2 = r_tensor[perm]
        if pred_next_latent_sigma1 is None:
            pred_next_latent_sigma1 = torch.zeros_like(pred_next_latent_mu1)
        if pred_next_latent_mu1.ndim == 2:  # shape (B, Z), no ensemble
            pred_next_latent_mu2 = pred_next_latent_mu1[perm]
            pred_next_latent_sigma2 = pred_next_latent_sigma1[perm]
        elif pred_next_latent_mu1.ndim == 3:  # shape (B, E, Z), using an ensemble
            pred_next_latent_mu2 = pred_next_latent_mu1[:, perm]
            pred_next_latent_sigma2 = pred_next_latent_sigma1[:, perm]
        else:
            raise NotImplementedError

        z_dist = F.smooth_l1_loss(h, h2, reduction='none')
        r_dist = F.smooth_l1_loss(r_tensor, reward2, reduction='none')
        if self.transition_model_type == '':
            transition_dist = F.smooth_l1_loss(pred_next_latent_mu1, pred_next_latent_mu2, reduction='none')
        else:
            transition_dist = torch.sqrt(
                (pred_next_latent_mu1 - pred_next_latent_mu2).pow(2) +
                (pred_next_latent_sigma1 - pred_next_latent_sigma2).pow(2)
            )

        bisimilarity = r_dist + self.discount * transition_dist
        loss = (z_dist - bisimilarity).pow(2).mean()
        return loss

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
        inputs_norm_tensor = torch.tensor(inputs_norm, dtype=torch.float32)
        inputs_next_norm_tensor = torch.tensor(inputs_next_norm, dtype=torch.float32)
        actions_tensor = torch.tensor(transitions['actions'], dtype=torch.float32)
        r_tensor = torch.tensor(transitions['r'], dtype=torch.float32)
        if self.args.cuda:
            inputs_norm_tensor = inputs_norm_tensor.cuda()
            inputs_next_norm_tensor = inputs_next_norm_tensor.cuda()
            actions_tensor = actions_tensor.cuda()
            r_tensor = r_tensor.cuda()

        # update the transition model and encoder
        transition_loss = self._update_transition_reward_model(inputs_norm_tensor, inputs_next_norm_tensor, actions_tensor, r_tensor)
        encoder_loss = self._update_actor_encoder(inputs_norm_tensor, inputs_next_norm_tensor, actions_tensor, r_tensor)
        total_loss = encoder_loss + transition_loss
        self.encoder_optim.zero_grad()
        self.transition_optim.zero_grad()
        total_loss.backward()
        self.encoder_optim.step()
        self.transition_optim.step()
        wandb.log({'Train/bisimilarity_loss': encoder_loss.item()}, step=epoch)
        wandb.log({'Train/transition_loss': transition_loss.item()}, step=epoch)

        # calculate the target Q value function
        with torch.no_grad():
            actions_next = self.actor_target_network(inputs_next_norm_tensor)
            q_next_value = self.critic_target_network(inputs_next_norm_tensor, actions_next)
            q_next_value = q_next_value.detach()
            target_q_value = r_tensor + self.args.gamma * q_next_value
            target_q_value = target_q_value.detach()
            clip_return = 1 / (1 - self.args.gamma) # clip the q value
            target_q_value = torch.clamp(target_q_value, -clip_return, 0)
        real_q_value = self.critic_network(inputs_norm_tensor, actions_tensor) # the q loss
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