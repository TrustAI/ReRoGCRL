import torch
import math
import numpy


def contrastive_aug(obs_tensor, g_tensor, actor_model, critic_model, epsilon, obs_high, obs_low):
    actor_model.eval()

    if not isinstance(obs_high, torch.Tensor):
        obs_high = torch.from_numpy(obs_high).float()
        obs_low = torch.from_numpy(obs_low).float()
    perturbed_obs = obs_tensor.clone().detach().requires_grad_(True)
    negative_obs = -perturbed_obs
    perturbed_obs.requires_grad = True
    a_t = actor_model.actor_encoder(torch.cat((perturbed_obs, g_tensor), dim=1))
    a_g = actor_model.actor_encoder(torch.cat((negative_obs, g_tensor), dim=1))

    loss = torch.dot(a_t.view(-1), a_g.view(-1)) / torch.max((torch.norm(a_t, p=2) * torch.norm(a_g, p=2)), torch.tensor(0.00001))
    actor_model.zero_grad() # zero the gradient
    loss.backward() # backward
    # Create the perturbed states by adjusting each pixel of the input states
    perturbed_obs = perturbed_obs + epsilon*perturbed_obs.grad.data.sign()
    eta = torch.clamp(perturbed_obs - obs_tensor, -epsilon, epsilon)
    perturbed_obs = torch.clamp(obs_tensor + eta, obs_low.mean().item(), obs_high.mean().item()).detach()
    # Return the perturbed input states
    return perturbed_obs