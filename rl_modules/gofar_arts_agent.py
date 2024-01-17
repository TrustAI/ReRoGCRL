from xml.dom import NoModificationAllowedErr
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from datetime import datetime
import numpy as np
from mpi4py import MPI
from mpi_utils.mpi_utils import sync_networks, sync_grads
from rl_modules.base_agent import BaseAgent
from rl_modules.models import actor, critic, value
from rl_modules.discriminator import Discriminator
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
GoFAR (Goal-conditioned f-Advantage Regression)

"""
class GoFAR_ARTS(BaseAgent):
    def __init__(self, args, env, env_params):
        super().__init__(args, env, env_params) 
        self.discount = 0.99
        # create the network
        self.actor_network = actor(env_params)
        self.value_network = value(env_params)
        # sync the networks across the cpus
        sync_networks(self.actor_network)
        sync_networks(self.value_network)
        # build up the target network
        self.actor_target_network = actor(env_params)
        self.value_target_network = value(env_params)
        # load the weights into the target networks
        self.actor_target_network.load_state_dict(self.actor_network.state_dict())
        self.value_target_network.load_state_dict(self.value_network.state_dict())

        self.discriminator = Discriminator(2 * env_params['goal'], lr=args.lr_critic)

        #define the transition model
        self.transition_model = make_transition_model(self.args.transition_model_type, self.args.encoder_feature_dim, env_params['action'], layer_width=256)
        # create CURL encoder (the 128 batch size is probably unnecessary)
        self.SimSR_actor = SimSR_actor(obs_shape=env_params['obs'], z_dim=self.args.encoder_feature_dim, batch_size=128, actor=self.actor_network, actor_target=self.actor_target_network)


        # if use gpu
        if self.args.cuda:
            self.actor_network.cuda()
            self.value_network.cuda()
            self.actor_target_network.cuda()
            self.value_target_network.cuda()
            self.discriminator.cuda()
            self.transition_model.cuda()

        # create the optimizer
        self.actor_optim = torch.optim.Adam(self.actor_network.parameters(), lr=self.args.lr_actor)
        self.value_optim = torch.optim.Adam(self.value_network.parameters(), lr=self.args.lr_critic)
        decoder_weight_lambda = 0.0000001
        self.transition_optim = torch.optim.Adam(self.transition_model.parameters(), lr=self.args.encoder_lr, weight_decay=decoder_weight_lambda)
        self.encoder_optim = torch.optim.Adam(self.actor_network.actor_encoder.parameters(), lr=self.args.encoder_lr)


    # soft update
    def _soft_update(self):
        self._soft_update_target_network(self.actor_target_network, self.actor_network)
        self._soft_update_target_network(self.value_target_network, self.value_network)

    # this function will choose action for the agent and do the exploration
    def _stochastic_actions(self, input_tensor):
        pi = self.actor_network(input_tensor)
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

    def _update_discriminator(self, future_p=None):
        # sample the episodes
        sample_batch = self.sample_batch(future_p=future_p)
        transitions = sample_batch['transitions']

        # start to do the update
        ag_norm = self.g_norm.normalize(transitions['ag'])
        g_norm = self.g_norm.normalize(transitions['g'])

        pos_pairs = torch.tensor(np.concatenate([g_norm, g_norm], axis=1), dtype=torch.float32)
        neg_pairs = torch.tensor(np.concatenate([ag_norm, g_norm], axis=1), dtype=torch.float32)

        if self.args.cuda:
            pos_pairs = pos_pairs.cuda()
            neg_pairs = neg_pairs.cuda()

        expert_d = self.discriminator.trunk(pos_pairs)
        policy_d = self.discriminator.trunk(neg_pairs)

        expert_loss = F.binary_cross_entropy_with_logits(
            expert_d,
            torch.ones(expert_d.size()).to(pos_pairs.device))
        policy_loss = F.binary_cross_entropy_with_logits(
            policy_d,
            torch.zeros(policy_d.size()).to(neg_pairs.device))

        gail_loss = expert_loss + policy_loss
        grad_pen = self.discriminator.compute_grad_pen(pos_pairs, neg_pairs, lambda_=self.args.disc_lambda)

        self.discriminator.optimizer.zero_grad()
        (gail_loss + grad_pen).backward()
        self.discriminator.optimizer.step()

    def _check_discriminator(self):
        transitions = self.buffer.sample(self.args.batch_size)
        ag_norm = self.g_norm.normalize(transitions['ag'])
        g_norm = self.g_norm.normalize(transitions['g'])
        goal_pair = torch.tensor(np.concatenate([g_norm, g_norm], axis=1), dtype=torch.float32)
        ag_pair = torch.tensor(np.concatenate([ag_norm, ag_norm], axis=1), dtype=torch.float32)
        diff_pair = torch.tensor(np.concatenate([ag_norm, g_norm], axis=1), dtype=torch.float32)
        if self.args.cuda:
            goal_pair = goal_pair.cuda()
            ag_pair = ag_pair.cuda()
            diff_pair = diff_pair.cuda()
        with torch.no_grad():
            goal_pair_score = self.discriminator.predict_reward(goal_pair).mean().cpu().detach().numpy()
            ag_pair_score = self.discriminator.predict_reward(ag_pair).mean().cpu().detach().numpy() 
            ag_g_score = self.discriminator.predict_reward(diff_pair).mean().cpu().detach().numpy()
        print(f"goal pair: {goal_pair_score:.3f}, ag pair: {ag_pair_score:.3f}, ag-g: {ag_g_score:.3f}")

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

        loss = torch.dot(a_t.view(-1), a_g.view(-1)) / torch.max((torch.norm(a_t, p=2) * torch.norm(a_g, p=2)), torch.tensor(0.00001))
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
    
    def _update_actor_encoder(self, inputs_norm_tensor, obs_norm_tensor, g_norm_tensor, inputs_next_norm_tensor, obs_next_norm_tensor, actions_tensor, r_tensor):
        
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
        obs_norm_tensor_shuffled = obs_next_norm_tensor
        obs_norm_tensor_shuffled_perturb = self._contrastive_fgsm_attack_train(obs_norm_tensor_shuffled, g_norm_tensor, self.SimSR_actor, epsilon=0.1, attack_obj='obs')
        s2_t = self.SimSR_actor.encode(torch.cat((obs_norm_tensor_shuffled, g_norm_tensor), dim=-1))
        s2_g = self.SimSR_actor.encode(torch.cat((obs_norm_tensor_shuffled_perturb, g_norm_tensor), dim=-1))
        L_s2 = torch.dot(s2_t.view(-1), s2_g.view(-1)) / torch.max((torch.norm(s2_t, p=2) * torch.norm(s2_g, p=2)), torch.tensor(0.00001))
        delta_s2 = torch.norm(s2_t - s2_g, p=2)
        
        robust_loss = 10000 * abs(L_s1/delta_s1 - L_s2/delta_s2)

        bisimilarity = robust_loss + self.discount * next_diff
        loss = torch.nn.HuberLoss()(z_diff, bisimilarity.detach())
        # print("r_diff:", r_diff)
        return loss, robust_loss, r_diff.mean()

    # update the network
    def _update_network(self, future_p=None, epoch=0):
        # sample the episodes
        sample_batch = self.sample_batch(future_p=future_p)
        transitions = sample_batch['transitions']
        # start to do the update
        io_norm = self.o_norm.normalize(transitions['initial_obs'])
        obs_norm = self.o_norm.normalize(transitions['obs'])
        ag_norm = self.g_norm.normalize(transitions['ag'])
        g_norm = self.g_norm.normalize(transitions['g'])

        inputs_initial_norm = np.concatenate([io_norm, g_norm], axis=1)
        inputs_norm = np.concatenate([obs_norm, g_norm], axis=1)
        obs_next_norm = self.o_norm.normalize(transitions['obs_next'])
        ag_next_norm = self.g_norm.normalize(transitions['ag_next'])
        g_next_norm = self.g_norm.normalize(transitions['g_next'])
        inputs_next_norm = np.concatenate([obs_next_norm, g_next_norm], axis=1)
        
        # transfer them into the tensor
        obs_norm_tensor = torch.tensor(obs_norm, dtype=torch.float32)
        g_norm_tensor = torch.tensor(g_norm, dtype=torch.float32)
        obs_next_norm_tensor = torch.tensor(obs_next_norm, dtype=torch.float32)
        inputs_initial_norm_tensor = torch.tensor(inputs_initial_norm, dtype=torch.float32)
        inputs_norm_tensor = torch.tensor(inputs_norm, dtype=torch.float32)
        inputs_next_norm_tensor = torch.tensor(inputs_next_norm, dtype=torch.float32)
        actions_tensor = torch.tensor(transitions['actions'], dtype=torch.float32)
        r_tensor = torch.tensor(transitions['r'], dtype=torch.float32) 
        # r_tensor = - torch.tensor(np.linalg.norm(transitions['ag_next']-transitions['g']), dtype=torch.float32) ** 2

        # obtain discriminator reward
        disc_inputs_norm_tensor = torch.tensor(np.concatenate([ag_norm, g_norm], axis=1), dtype=torch.float32)

        if self.args.reward_type == 'disc':
            if self.args.cuda:
                disc_inputs_norm_tensor = disc_inputs_norm_tensor.cuda()
            r_tensor = self.discriminator.predict_reward(disc_inputs_norm_tensor)
        elif self.args.reward_type == 'positive':
            r_tensor = r_tensor + 1.
        elif self.args.reward_type == 'square':
            r_tensor = - torch.tensor(np.linalg.norm(ag_next_norm-g_norm, axis=1) ** 2, dtype=torch.float32).unsqueeze(1)
        elif self.args.reward_type == 'laplace':
            r_tensor = - torch.tensor(np.linalg.norm(ag_next_norm-g_norm, ord=1, axis=1) ** 2, dtype=torch.float32).unsqueeze(1)

        if self.args.cuda:
            obs_norm_tensor = obs_norm_tensor.cuda()
            g_norm_tensor = g_norm_tensor.cuda()
            obs_next_norm_tensor = obs_next_norm_tensor.cuda()
            inputs_initial_norm_tensor = inputs_initial_norm_tensor.cuda()
            inputs_norm_tensor = inputs_norm_tensor.cuda()
            inputs_next_norm_tensor = inputs_next_norm_tensor.cuda()
            actions_tensor = actions_tensor.cuda()
            r_tensor = r_tensor.cuda()

        # update the transition model and encoder
        transition_loss = self._update_transition_model(inputs_norm_tensor, inputs_next_norm_tensor, actions_tensor, r_tensor)
        encoder_loss, robust_loss, r_diff = self._update_actor_encoder(inputs_norm_tensor, obs_norm_tensor, g_norm_tensor, inputs_next_norm_tensor, obs_next_norm_tensor, actions_tensor, r_tensor)
        total_loss = encoder_loss + transition_loss
        self.encoder_optim.zero_grad()
        self.transition_optim.zero_grad()
        total_loss.backward()
        
        wandb.log({'Train/bisimilarity_loss': encoder_loss.item()}, step=epoch)
        wandb.log({'Train/robust_loss': robust_loss.item()}, step=epoch)
        wandb.log({'Train/transition_loss': transition_loss.item()}, step=epoch)
        wandb.log({'Train/r_diff': r_diff.item()}, step=epoch)

        # Calculate value loss
        v_initial = self.value_network(inputs_initial_norm_tensor)
        v_current = self.value_network(inputs_norm_tensor)
        with torch.no_grad():
            v_next = self.value_target_network(inputs_next_norm_tensor).detach()
            v_onestep = (r_tensor + self.args.gamma * v_next).detach()

        e_v =  v_onestep - v_current 

        v_loss0 = (1 - self.args.gamma) * v_initial 
        if self.args.f == 'chi':
            v_loss1 = torch.mean((e_v + 1).pow(2))
        elif self.args.f == 'kl':
            v_loss1 = torch.log(torch.mean(torch.exp(e_v)))
        value_loss = (v_loss0 + v_loss1).mean()

        # Compute policy loss (L2 because Gaussian with fixed sigma)
        if self.args.f == 'chi':
            w_e = torch.relu(e_v + 1).detach()
        elif self.args.f == 'kl':
            w_e = torch.clamp(torch.exp(e_v.detach()), 0, 10)
        actions_real = self.actor_network(inputs_norm_tensor, detach_encoder=True)
        actor_loss = torch.mean(w_e * torch.square(actions_real - actions_tensor))

        # update the actor network
        self.actor_optim.zero_grad()
        actor_loss.backward()
        sync_grads(self.actor_network)
        self.actor_optim.step()

        # update the value_network
        self.value_optim.zero_grad()
        value_loss.backward()
        sync_grads(self.value_network)
        self.value_optim.step()
