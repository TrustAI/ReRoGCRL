import numpy as np 
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, Categorical

# AutoLiRPA Convex relaxation of neural networks.
from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import PerturbationLpNorm
from auto_LiRPA.bound_ops import BoundTanh

"""
the input x in both networks should be [o, g], where o is the observation and g is the goal.

"""

# Inverse tanh torch function
def atanh(z):
    return 0.5 * (torch.log(1 + z) - torch.log(1 - z))

# Initialize Policy weights
def weights_init_(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight, gain=1)
        torch.nn.init.constant_(m.bias, 0)

# Tie the weights of two networks
def tie_weights(src, trg):
    assert type(src) == type(trg)
    trg.weight = src.weight
    trg.bias = src.bias

# define the actor encoder network
class actor_encoder(nn.Module):
    def __init__(self, env_params):
        super(actor_encoder, self).__init__()
        self.fc1 = nn.Linear(env_params['obs'] + env_params['goal'], 256)

    def forward(self, x, detach=False):
        x = F.relu(self.fc1(x))
        # stop update the encoder
        if detach:
            x = x.detach()
        return x
    
    def copy_conv_weights_from(self, source):
        """Tie convolutional layers"""
        # only tie conv layers
        for i in range(self.num_layers):
            tie_weights(src=source.convs[i], trg=self.convs[i])

# define the actor network
class actor(nn.Module):
    def __init__(self, env_params):
        super(actor, self).__init__()
        self.max_action = env_params['action_max']
        self.actor_encoder = actor_encoder(env_params)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 256)
        self.action_out = nn.Linear(256, env_params['action'])
        
        self.apply(weights_init_)

    def forward(self, x, detach_encoder=False):
        encoded = self.actor_encoder(x, detach=detach_encoder)
        x = F.relu(self.fc2(encoded))
        x = F.relu(self.fc3(x))
        actions = self.max_action * torch.tanh(self.action_out(x))

        return actions
    
    # Obtain element-wise lower and upper bounds for actor network through convex relaxations.
    def actor_bound(self, phi_lb, phi_ub, beta=1.0, eps=None, norm=np.inf, upper=True, lower=True, phi = None, center = None):
        if self.use_loss_fusion: # Use loss fusion (not typically enabled)
            assert center is not None
            ptb = PerturbationLpNorm(norm=norm, eps=eps, x_L=phi_lb, x_U=phi_ub)
            x = BoundedTensor(phi, ptb)
            val = self.fc_action(x, center.detach())
            ilb, iub = self.fc_action.compute_bounds(IBP=True, method=None)
            if beta > 1e-10:
                clb, cub = self.fc_action.compute_bounds(IBP=False, method="backward", bound_lower=False, bound_upper=True)
                ub = cub * beta + iub * (1.0 - beta)
                return ub
            else:
                return iub
        else:
            assert center is None
            # Invoke auto_LiRPA for convex relaxation.
            ptb = PerturbationLpNorm(norm=norm, eps=eps, x_L=phi_lb, x_U=phi_ub)
            x = BoundedTensor(phi, ptb)
            if self.use_full_backward:
                clb, cub = self.fc_action.compute_bounds(x=(x,), IBP=False, method="backward")
                return cub, clb
            else:
                ilb, iub = self.fc_action.compute_bounds(x=(x,), IBP=True, method=None)
                if beta > 1e-10:
                    clb, cub = self.fc_action.compute_bounds(IBP=False, method="backward")
                    ub = cub * beta + iub * (1.0 - beta)
                    lb = clb * beta + ilb * (1.0 - beta)
                    return ub, lb
                else:
                    return iub, ilb

    
# define the encoder for a_g and s_g
class ag_actor_encoder(nn.Module):
    def __init__(self, env_params):
        super(ag_actor_encoder, self).__init__()
        self.max_action = env_params['action_max']
        self.fc1 = nn.Linear(env_params['goal'] + env_params['goal'], 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 256)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))

        return x
    
# define the actor network
class ag_actor(nn.Module):
    def __init__(self, env_params):
        super(ag_actor, self).__init__()
        self.max_action = env_params['action_max']
        self.encoder = ag_actor_encoder(env_params)
        self.action_out = nn.Linear(256, env_params['action'])
        
        self.apply(weights_init_)

    def forward(self, x):
        encoded = self.encoder(x)
        actions = self.max_action * torch.tanh(self.action_out(encoded))

        return actions

# define the actor network
class actor_inverse(nn.Module):
    def __init__(self, env_params):
        super(actor_inverse, self).__init__()
        self.max_action = env_params['action_max']
        self.fc1 = nn.Linear(3*env_params['goal'], 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 256)
        self.action_out = nn.Linear(256, env_params['action'])
        
        self.apply(weights_init_)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        actions = self.max_action * torch.tanh(self.action_out(x))

        return actions

# define the planner network 
class planner(nn.Module):
    def __init__(self, env_params):
        super(planner, self).__init__()
        self.fc1 = nn.Linear(2 * env_params['goal'], 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 256)
        self.action_out = nn.Linear(256, env_params['goal'])
        
        self.apply(weights_init_)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        actions = self.action_out(x)

        return actions

class critic_encoder(nn.Module):
    def __init__(self, env_params):
        super(critic_encoder, self).__init__()
        self.max_action = env_params['action_max']
        self.fc1 = nn.Linear(env_params['obs'] + env_params['goal'] + env_params['action'], 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 256)

    def forward(self, x, actions, detach=False):
        x = torch.cat([x, actions / self.max_action], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        if detach:
            x = x.detach()

        return x

class critic(nn.Module):
    def __init__(self, env_params, activation=None):
        super(critic, self).__init__()
        self.activation = activation
        self.max_action = env_params['action_max']
        self.critic_encoder = critic_encoder(env_params)
        self.q_out = nn.Linear(256, 1)

        self.apply(weights_init_)

    def forward(self, x, actions, detach_encoder=False):
        encoded = self.critic_encoder(x, actions, detach=detach_encoder)
        q_value = self.q_out(encoded)
        if self.activation == 'sigmoid':
            q_value = torch.sigmoid(q_value)
        return q_value
    
    # Obtain element-wise lower and upper bounds for critic network through convex relaxations.
    def critic_bound(self, phi_lb, phi_ub, a_lb, a_ub, beta=1.0, eps=None, phi=None, action=None, norm=np.inf, upper=True, lower=True):
        x_L = torch.cat([phi_lb, a_lb], dim=1)
        x_U = torch.cat([phi_ub, a_ub], dim=1)
        ptb = PerturbationLpNorm(norm=norm, eps=eps, x_L=x_L, x_U=x_U)
        x = BoundedTensor(torch.cat([phi, action], dim=1), ptb)
        ilb, iub = self.fc_critic.compute_bounds(x=(x,), IBP=True, method=None)
        if beta > 1e-10:
            clb, cub = self.fc_critic.compute_bounds(IBP=False, method="backward")
            ub = cub * beta + iub * (1.0 - beta)
            lb = clb * beta + ilb * (1.0 - beta)
            return ub, lb
        else:
            return iub, ilb

class doublecritic(nn.Module):
    def __init__(self, env_params):
        super(doublecritic, self).__init__()
        self.max_action = env_params['action_max']
        self.fc1 = nn.Linear(env_params['obs'] + env_params['goal'] + env_params['action'], 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 256)
        self.q1_out = nn.Linear(256, 1)

        self.fc4 = nn.Linear(env_params['obs'] + env_params['goal'] + env_params['action'], 256)
        self.fc5 = nn.Linear(256, 256)
        self.fc6 = nn.Linear(256, 256)
        self.q2_out = nn.Linear(256, 1)

        self.apply(weights_init_)

    def forward(self, x, actions):
        x = torch.cat([x, actions / self.max_action], dim=1)
        x1 = F.relu(self.fc1(x))
        x1 = F.relu(self.fc2(x1))
        x1 = F.relu(self.fc3(x1))
        q1_value = self.q1_out(x1)

        x2 = F.relu(self.fc4(x))
        x2 = F.relu(self.fc5(x2))
        x2 = F.relu(self.fc6(x2))
        q2_value = self.q2_out(x2)

        return q1_value, q2_value
    
    def Q1(self, x, action):
        x = torch.cat([x, action / self.max_action], dim=1)
        x1 = F.relu(self.fc1(x))
        x1 = F.relu(self.fc2(x1))
        x1 = F.relu(self.fc3(x1))
        q1_value = self.q1_out(x1)
        
        return q1_value

class value(nn.Module):
    def __init__(self, env_params):
        super(value, self).__init__()
        self.fc1 = nn.Linear(env_params['obs'] + env_params['goal'], 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 256)
        self.q_out = nn.Linear(256, 1)

        self.apply(weights_init_)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        q_value = self.q_out(x)

        return q_value