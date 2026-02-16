
import os
import torch
import numpy as np
import BML_ops, BML


params= {'n_numbers':5, # sample dimension
         'mu_lr':0.1,
         'sigma_lr':1e-6,
         'batch_size':10,
         'prb_inc':1.0,
         'samples_per_train':5, # number of noise samples for each phi representation in training == replications of mu in training
         'n_units':32, # dimension of the hidden layer
         'keep_prob':1.,
         'eps':1e-8,
         'min_eps':0.0001,
         'eps_0':1.,
         'epsilon':12,
         'min_range_test':0, # minimum range of distribution of test set
         'max_range_test':1, # maximum range of distribution of test set
         'train_noise_factor':True, # add noise to mu
         'test_set_size':1,
         'noise_type':'gumbel',
         'anneal_rate':1e-5,
         'n_spochs':2000, # notice early stopping condition
         }


def main():
    
    batch_size = params['batch_size']
    n_numbers = params['n_numbers']
    prob_inc = params['prob_inc']
    epsilon = params['epsilon']
    min_range_test = params['min_range_test']
    max_range_test = params['max_range_test']
    train_noise_factor = params['train_noise_factor']
    noise_type = params['noise_type']
    samples_per_num_train = params['samples_per_num_train']
    test_set_size = params['test_set_size']

    mu_lr = params['mu_lr']
    sigma_lr = params['sigma_lr']

    test_performance_file = os.path.join('Reports', 'Direct_bipartite_matching_signal-to-noise_log.txt')

    train_set= BML_ops.uniform_ordered_sample(batch_size, n_numbers, prob_inc, 0, 1)
    direct_permute= BML.Direct_Perrmutation(params)

    train_loss_history, epoch_history, sigma_history= direct_permute.train_model(train_set)
    trained_direct_permute= BML.Direct_Perrmutation(params)
    trained_direct_permute.perm_encoder.load_state_dict(torch.load(os.path.join(BML.trained_models_path, str(n_numbers) + '_' + str(samples_per_num_train) + '_' + 'best_state_dict.pkl')))

    test_iter= 0
    while test_iter < test_set_size:
        test_iter += 1
        test_set= BML_ops.uniform_ordered_sample(1, n_numbers, prob_inc, min_range_test, max_range_test)
        test_ordered, test_random, test_perms= test_set[0], test_set[1], test_set[2]

        test_l2_loss, test_l1_loss, test_prop_wrong, test_prop_any_wrong, test_kendall_tau= trained_direct_permute.evaluate(test_ordered, test_random, test_perms, 1)

        with open(test_performance_file, 'a') as t_file:
            t_file.write(str(n_numbers) + '\t' + str(epsilon) + '\t' + str(sigma_lr) + '\t' + str(batch_size) + '\t' +
                         str(samples_per_num_train) + '\t' + str(train_noise_factor) +  '\t' + str(noise_type) + '\t' +
                         str("{0:.5f}".format(sigma_history[-1])) + '\t' + + str(test_prop_wrong.item()) + '\t' + 
                         str(test_prop_any_wrong.item()) + '\t' + str(test_kendall_tau))
        
    print('TestSet Measures')
    print("test_l1_loss", torch.mean(test_l1_loss).item())
    print("test_l2_loss", torch.mean(test_l2_loss).item())
    print("test_prop_wrong", test_prop_wrong)
    print("test_prop_any_wrong", test_prop_any_wrong)
    print("test_kendall_tau", test_kendall_tau, '\n')
    
