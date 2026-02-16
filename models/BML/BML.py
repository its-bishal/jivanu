""" 
Bipartite Matching Loss:-
Used in models like Detection Transformers(DETR) 
To match predicted objects with ground truth objects for bounding box and class prediction.
Uses Hungarian algorithm to find optimal assignment between a fixed-sized set of predictions 
and the ground truth targets, minimizing a combined cost.
"""

import numpy as np
import torch
import torch.nn as nn
import BML_ops
import os

is_cuda= torch.cuda.is_available()

def ensure_dir(folder_path):
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

def to_var(x):
    if is_cuda:
        x= x.cuda()
    return x

dir_path= os.path.dirname(os.path.realpath(__file__))
trained_model_path= os.path.join(dir_path, 'Model_pkls')
ensure_dir(trained_model_path)

reports_path= os.path.join(dir_path, 'Reports')
ensure_dir(reports_path)

"""Model class for encoder"""
class Encoding_Net(nn.Module):
    def __init__(self, latent_dim, output_dim, dropout_prob, samples_per_num):
        """
        Args:
        latent_dim: number of neurons in latent layer
        output_dim: dimension of log alpha square matrix
        """
        super(Encoding_Net, self).__init__()
        self.output_dim= output_dim
        self.sample_per_num= samples_per_num

        self.encoder= nn.Sequential(
            nn.Linear(1, latent_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_prob),
            nn.Linear(latent_dim, output_dim),
            nn.Dropout(p=dropout_prob)
        )

    def forward(self, x):
        # Using same network results to reshaped data for to occupy the batch position
        phi_x= self.encoder(x.view(-1, 1))
        phi_x= phi_x.reshape(-1, self.output_dim, self.output_dim)
        return phi_x

class Sigma_Net(nn.Module):
    def __init__(self, dim):
        super(Sigma_Net, self).__init__()
        self.dim= dim

        self.sigma_encoder= nn.Sequential(
            nn.Linear(self.dim, 1),
            nn.Softplus()
        )
    
    def forward(self, x):
        sigma_x= self.sigma_encoder(x)
        return sigma_x

class Direct_Permutation():
    def __init__(self, params):
        # create a neural network
        self.dropout_prob= 1. - params['keep_prob']
        self.latent_dim= params['n_units']
        self.output_dim= params['n_numbers']
        self.eps = params['eps']
        self.n_epochs = params['n_epochs']
        self.n_numbers = params['n_numbers']
        self.epsilon = params['epsilon']
        self.batch_size = params['batch_size']
        self.annealing_rate = params['anneal_rate']
        self.eps_0, self.ANNEAL_RATE, self.min_eps = params['eps_0'], params['anneal_rate'], params['min_eps']
        self.samples_per_num_train = params['samples_per_num_train']
        self.train_noise_factor = params['train_noise_factor']
        self.noise_type = params['noise_type']

        self.perm_encoder= Encoding_Net(latent_dim=self.latent_dim, output_dim=self.output_dim, dropout_prob=self.dropout_prob, samples_per_num=self.samples_per_num_train)
        self.sigma_encoder= Sigma_Net(dim=self.n_numbers)

        if torch.cuda.is_available():
            self.perm_encoder.cuda()
            self.sigma_encoder.cuda()
        
        self.optimizer_phi= torch.optim.Adam(self.perm_encoder.parameters(), lr= params['mu_lr'], eps=self.eps)
        self.optimizer_sigma= torch.optim.SGD(self.sigma_encoder.parameters(), lr=params['sigma_lr'])
        self.training_iter= 0

    def train_model(self, train_set):
        # tiled variables to compare to many permutations
        train_ordered, train_random, train_perms= train_set[0], train_set[1], train_set[2]
        
        train_ordered_tiled= train_ordered.repeat(self.samples_per_num_train, 1)
        train_random_tiled= train_random.repeat(self.samples_per_num_train, 1)
        train_perms_tiled= train_perms.repeat(self.samples_per_num_train, 1)

        train_loss_history= []
        sigma_history= []
        epoch_history= []

        # early stopping initialization
        epochs_no_improve= 0
        max_epochs_stop= 50
        best_loss= 99999

        for epoch in range(self.n_epochs):
            epoch_history.append(epoch)
            # training phase of permutation encoder net
            self.perm_encoder.train()
            self.sigma_encoder.train()

            x_in= to_var(train_random).detach()
            train_ordered_tiled= to_var(train_ordered_tiled).detech()

            # obtain log alpha, log alpha with noise
            log_alpha= self.perm_encoder(x_in)
            sigma= self.sigma_encoder(x_in)

            log_alpha_with_noise, noise_sigma= self.phi_sigma_gamma(log_alpha, self.samples_per_num_train, self.noise_type, self.train_noise_factor, sigma)

            # solving a matching problem for a batch of matrices
            hungarian_matching_index_solution_z_phi_gamma= BML_ops.hungarian_matching(log_alpha_with_noise)
            hungarian_matching_permutation_matrix= BML_ops.list_to_matrix(hungarian_matching_index_solution_z_phi_gamma)
            hungarian_matching_permutation= BML_ops.invert_permutation(hungarian_matching_index_solution_z_phi_gamma)

            train_l2_loss, _, _, _, _= self.build_l2s_loss(train_ordered_tiled, train_random_tiled, hungarian_matching_permutation, train_perms_tiled)
            encoder_gradient_direction_matrix= self.direction_encoder_gradient_calculate(log_alpha_with_noise, hungarian_matching_permutation_matrix, train_perms, train_l2_loss, train_random, self.samples_per_num_train)

            # calculate loss to optimize phi encoder
            encoder_gradient_direction_matrix= (1. /1.) * encoder_gradient_direction_matrix
            encoder_loss= torch.sum(log_alpha_with_noise * to_var(encoder_gradient_direction_matrix))

            # calculate loss to optimize sigma encoder
            sigma_loss_calc= noise_sigma * to_var(encoder_gradient_direction_matrix)
            sigma_loss= torch.mean(sigma_loss_calc)

            self.optimizer_phi.zero_grad() # optimize on phi
            self.optimizer_sigma.zero_grad() # optimize on sigma

            encoder_loss.backward(retain_graph=True)
            sigma_loss.backward()

            self.optimizer_phi.step()
            self.optimizer_sigma.step()

            self.training_iter +=1
            if self.training_iter%50==0:
                print(f"Epoch:{self.training_iter} Loss:{torch.mean(train_l2_loss).item():.7f}")
            
            sigma_history.append(torch.mean(sigma).item())
            train_loss_history.append(torch.mean(train_l2_loss).item())

            # update the progress bar
            if torch.mean(train_l2_loss).item() < best_loss:
                best_loss= torch.mean(train_l2_loss).item()
                epochs_no_improve= 0
                torch.save(self.perm_encoder.state_dict(), os.path.join(trained_model_path, str(self.n_numbers) + '_' + str(self.samples_per_num_train) + '_' + 'best_state_dict_pkl'))
            elif torch.mean(train_l2_loss).item() >= best_loss:
                epochs_no_improve += 1
                if epochs_no_improve >= max_epochs_stop:
                    torch.save(self.perm_encoder.state_dict(), os.path.join(trained_model_path, str(self.n_numbers) + '_' + str(self.samples_per_num_train) + '_' + 'best_state_dict_pkl'))
                    print("Early stopping ! Total epochs:", epoch, "training loss", torch.mean(train_l2_loss).item())
                    print("Training completed")
                    return train_loss_history, epoch_history, sigma_history
        print("Training Completed")
        return train_loss_history, epoch_history, sigma_history
    
    def calculate_direction_encoder_gradient(self, log_alpha_with_noise, log_alpha_with_noise_permutation_matrix, train_perms, l2_diff, x_sampled, samples_per_num_train):
        with torch.no_grad():
            log_alpha_with_noise_w_e_theta= log_alpha_with_noise.clone()
            # batches= train_perms.size()[0]
            reattempt= True
            while reattempt:            
                n_num= self.n_numbers
                perturbation= self.epsilon * (x_sampled.data ** 2) # shape:(batches, n_numbers)

                # create ground truth mask using one-hot encoding
                # train_perms.data: (batches, n_numbers) -> where each value is the row_index
                # one_hot: (batches, n_numbers, n_numbers) where last dim is the classes (row)
                # result to be obtained (batches, row_indeex, column_index)
                gt_one_hot= torch.nn.function.one_hot(train_perms.data.long(), num_classes=n_num)
                gt_one_hot= gt_one_hot.permute(0, 2, 1)

                # convert 0/1 mask to +1/-1 multipliers
                # 1 (GT position) -> +1.0; 0 (Non GT position) -> -1.0
                sign_mask= 2.0 * gt_one_hot - 1.0
                
                # Combine sign mask with perturbation values
                # perturbation is (batches, n_numbers) -> unsqueeze to (batches, 1, n_numbers)
                # broadcast accross all rows to obtain result: (batches, row_index, column_index)
                batch_update= sign_mask * perturbation.unsqueeze(1)

                # shape: (samples_per_num_train * batches, rows, columns)
                full_update= batch_update.repeat(samples_per_num_train, 1, 1)

                log_alpha_with_noise_w_e_theta += full_update

                # Solve a matching problem for a batch of matrices
                hungarian_matching_index_solution_with_epsilon_theta= BML_ops.hungarian_matching(log_alpha_with_noise_w_e_theta)
                hungarian_matching_permutation_matrix_with_epsilon_theta= BML_ops.list_to_matrix(hungarian_matching_index_solution_with_epsilon_theta)

                encoder_direction_matrix= (-1) * hungarian_matching_permutation_matrix_with_epsilon_theta + log_alpha_with_noise_permutation_matrix
                encoder_direction_matrix= encoder_direction_matrix.type(torch.float)

                n= log_alpha_with_noise.size()[0]
                batch_size= log_alpha_with_noise.size()[0]
                if torch.all(torch.eq(encoder_direction_matrix, torch.zeros([batch_size, n, n]))) and torch.sum(l2_diff) > 0:
                    self.epsilon *= 1.1
                    print("*************************zero gradients loss positive")
                    print("*********increasing epsilon by 10%")
                else:
                    reattempt= False
            return encoder_direction_matrix


    def build_l2_loss(self, ordered_tiled, random_tiled, hungarian_matching_permutation, perms):
        
        ordered_inf_learned_tiled= BML_ops.batch_split_permutation(random_tiled, hungarian_matching_permutation)
        ordered_inf_learned_tiled= to_var(ordered_inf_learned_tiled.view(-1, self.n_numbers))

        ordered_tiled= ordered_tiled.view(-1, self.n_numbers)

        l_diff= torch.abs(ordered_tiled - ordered_inf_learned_tiled)
        l2_diff= torch.mul(l_diff, l_diff)
        l2_diff= l2_diff.type(torch.float)

        diff_perms= torch.abs(hungarian_matching_permutation - perms)
        diff_perms= diff_perms.type(torch.float)

        prop_wrong= -torch.mean(torch.sign(-diff_perms)) # the proportion of errors in sorting
        prop_any_wrong= -torch.mean(torch.sign(-torch.sum(diff_perms, dim=1))) # the proportion of sequences where there was at least one error
        kendall_tau= torch.mean(BML_ops.kendall_tau(hungarian_matching_permutation, perms))

        return l2_diff, l_diff, prop_wrong, prop_any_wrong, kendall_tau
    
    def evaluate(self, eval_ordered, eval_random, eveal_perms, samples_per_num):
        self.perm_encoder.eval()

        with torch.no_grad():
            repeat_factor= samples_per_num if samples_per_num > 1 else 1

            eval_ordered_tiled= eval_ordered(repeat_factor, 1)
            eval_random_tiled= eval_ordered(repeat_factor, 1)
            eval_perms_tiled= eval_ordered(repeat_factor, 1)

            eval_ordered_tiled, eval_random_tiled= self.dataset_loader(eval_ordered_tiled), self.dataset_loader(eval_random_tiled)
            x_in= eval_random

            if torch.cuda.is_available():
                x_in= x_in.cuda().detach()
                eval_ordered_tiled= eval_ordered_tiled.cuda().detach()
            else:
                x_in= x_in.detach()
                eval_ordered_tiled= eval_ordered_tiled.detach()
            
            log_alpha= self.perm_encoder(x_in)
            log_alpha_with_noise= self.phi_and_gamma(log_alpha, samples_per_num, self.noise_type, noise_factor=False)

            # solve a matching problem for a batch of matrices
            hungarian_matching_index_solution_z_phi_gamma= BML_ops.hungarian_matching(log_alpha_with_noise)
            hungarian_matching_permutation= BML_ops.invert_permutation(hungarian_matching_index_solution_z_phi_gamma)

            test_l2_loss, test_l1_loss, prop_wrong, prop_any_wrong, kendall_tau= self.build_l2_loss(eval_ordered_tiled, eval_random_tiled, eval_perms_tiled, hungarian_matching_permutation, eval_perms_tiled)
            return test_l2_loss, test_l1_loss, prop_wrong, prop_any_wrong, kendall_tau
        

    def dataset_loader(self, data_set):
        data_set_tiled= data_set.view(-1, self.n_numbers, 1)
        return data_set_tiled
    
    def sample_logistic(self, shape):
        # draw samples from logistic distribution with specified parameters
        samples= torch.from_numpy(np.random.logistic(loc=0.0, scale=1.0, size=shape))
        return samples.type(torch.float)
    
    def sample_gumbel(self, shape):
        beta= np.sqrt(18. / np.square(np.pi)) # for expectancy 0 and variance 3
        mu= -beta * np.euler_gamma
        U= np.random.gumbel(loc=mu, scale=beta, size=shape)

        return torch.from_numpy(U).float()
    
    def phi_and_gamma(self, log_alpha, samples_per_num, noise_type, noise_factor):
        n= log_alpha.size()[1]
        log_alpha= log_alpha.view(-1, n, n)
        batch_size= log_alpha.size()[0]

        repeat_factor= samples_per_num if samples_per_num > 1 else 1
        log_alpha_tiled= log_alpha.repeat(repeat_factor, 1, 1)

        if noise_factor and noise_type in ("logistic", "gumbel"):
            sampler= {
                "logistic": self.sample_logistic, 
                "gumbel": self.sample_gumbel
            }[noise_type]
        else:
            log_alpha_with_noise= log_alpha_tiled

        return log_alpha_with_noise
    
    def phi_sigma_gamma(self, log_alpha, samples_per_num, noise_type, noise_factor, sigma):
        n= log_alpha.size()[1]
        log_alpha= log_alpha.view(-1, n, n)
        batch_size= log_alpha.size()[0]
        
        repeat_factor= samples_per_num if samples_per_num > 1 else 1
        log_alpha_tiled= log_alpha.repeat(repeat_factor, 1, 1)

        if noise_factor and noise_type in ("logistic", "gumbel"):
            sampler_map= {
                "logistic": self.sample_logistic, 
                "gumbel": self.sample_gumbel
                }
            noise= to_var(sampler_map[noise_type](batch_size * samples_per_num, n, n))

            sigma_tiled= sigma.repeat(samples_per_num, 1).unsqueeze(-1)
            noise_sigma_tiled= sigma_tiled * noise

            log_alpha_with_noise= log_alpha_tiled  + noise_sigma_tiled
        else:
            noise_sigma_tiled= torch.zeros_like(log_alpha_tiled)
            log_alpha_with_noise= log_alpha_tiled
        return log_alpha_with_noise, noise_sigma_tiled
    

