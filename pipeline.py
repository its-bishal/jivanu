
import os
import yaml
import torch
import numpy as np

from models.BML import BML, BML_ops
from losses import (
    L1SortingLoss,
    L2SortingLoss,
    PermutationLoss,
    CombinedSortingLoss
)

from utils.utils import (
    proportion_any_wrong,
    proportion_wrong
)

# Config loader
def load_config(path: str= "pipeline.yaml") -> dict:
    """
    Load and flatten the YAML config into the flat dict that BML.Direct_Permutation expects.
    while also preserving nested sub-sections.
    
    Returns:
        flat: A single dict with all leaf keys accessible at the top  level.
    """
    with open(path, "r") as f:
        raw= yaml.safe_load(f)
    
    # flatten all leaf values to top level for backward compatibility
    flat= {}
    for section, values in raw.items():
        if isinstance(values, dict):
            flat.update(values)
        else:
            flat[section]= values
    
    flat["_raw"]= raw # keep raw sections accessible as well
    return flat

# BML Pipeline
class BMLPipeline:
    """
    End-to-end piepline for training and evaluating a Direct_Permutation model.
    Args:
        config (dict): flat config dict produced by load_config()
    """

    def __init__(self, config: dict):
        self.cfg= config
        self._set_seed(config.get("seed", 42))
        BML.ensure_dir(config.get("model_dir", "Model_pkls"))
        BML.ensure_dir(config.get("reports_dir", "Reports"))

        self.loss_fn= CombinedSortingLoss(
            lambda_l2= config.get("lambda_l2", 1.0),
            lambda_perm= config.get("lambda_perm", 0.1),
        )
    
    # helpers
    @staticmethod
    def _set_seed(seed:int):
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    
    # data
    def build_train_set(self):
        cfg= self.cfg
        return BML_ops.uniform_ordered_sample(
            n_lists= cfg["batch_size"],
            n_numbers= cfg["n_numbers"],
            prob_inc= cfg["prob_inc"],
            min_range= 0.0,
            max_range= 1.0,
        )
    
    def built_test_set(self):
        cfg= self.cfg
        return BML_ops.uniform_ordered_sample(
            n_lists= 1,
            n_numbers= cfg["n_numbers"],
            prob_inc= cfg["prob_inc"],
            min_range= cfg.get("min_range_test", 0.0),
            max_range= cfg.get("max_range_test", 1.0),
        )
    
    # train
    def train(self) -> tuple:
        """
        Build a fresh Direct_permutation model, train it and return the model together with training history
        
        Returns:
            model: trained BML.Direct_Permutation instance
            train_loss_history: list of per-epoch mean L2 loss value
            epoch_history: list of epoch indices
            sigma_history: list of per epoch mean sigma values
        """
        train_set= self.build_train_set()
        model= BML.Direct_Permutation(self.cfg)

        print("=" * 60)
        print(f" Training | n_numbers= {self.cfg["n_numbers"]}"
              f"spochs= {self.cfg.get('N_epochs', 2000)}")
        print("=" * 60)

        train_loss_history, epoch_history, sigma_history= model.train_model(train_set)

        print(f"\nBest training loss: {min(train_loss_history):.7f}")
        print(f"Final sigma: {sigma_history[-1]:.7f}")

        return model, train_loss_history, epoch_history, sigma_history
    
    # evaluation
    def evaluate(self, model: BML.Direct_Permutation) -> dict:
        """
        Evaluate the trained model on a held-out test set.
        
        Args:
            model: a trained Direct_Permutation instance (or freshly loaded)
        
        Returns:
            dict of evaluation metrics
        """
        cfg= self.cfg
        test_set_size= cfg.get("test-set_size", 1)

        all_l1, all_l2, all_pw, all_paw, all_kt= [], [], [], [], []

        for _ in range(test_set_size):
            test_set= self.built_test_set()
            test_ordered, test_random, test_perms= test_set

            l2, l1, pw, paw, kt= model.evaluate(
                test_ordered, test_random, test_perms, samples_per_num=1
            )
            all_l2.append(torch.mean(l1).item())
            all_l1.append(torch.mean(l1).item())
            all_pw.append(pw.item() if torch.is_tensor(pw) else float(pw))
            all_paw.append(paw.item() if torch.is_tensor(paw) else float(paw))
            all_kt.append(float(kt))
        
        metrics= {
            "mean_l2": float(np.mean(all_l2)),
            "mean_l1": float(np.mean(all_l1)),
            "prop_wrong": float(np.mean(all_pw)),
            "prop_any_wrong": float(np.mean(all_paw)),
            "keandall_tau": float(np.mean(all_kt)),
        }
        return metrics
    
    # logging
    def log_test_results(self, metrics: dict, sigma_history: list):
        """Append a tab-separated result row to the test log file."""
        cfg= self.cfg
        log_path= cfg.get("test_log_file", "Reports/test_log.txt")
        BML.ensure_dir(os.path.dirname(log_path))

        row= "\t".join([
            str(cfg.get("n_numbers")),
            str(cfg.get("epsilon")),
            str(cfg.get("sigma_lr")),
            str(cfg.get("batch_size")),
            str(cfg.get("samples_per_train")),
            str(cfg.get("train_noise_factor")),
            str(cfg.get("noise_type")),
            f"{sigma_history[-1]:.5f}",
            f"{metrics['prop_wrong']:.5f}",
            f"{metrics['prop_any_wrong']:.5f}",
            f{{metrics["kendall_tau"]:.5f}}, 
        ]) + "\n"

        with open(log_path, "a") as f:
            f.write(row)
    
    def print_metrics(self, metrics: dict):
        print("\n" + "=" * 60)
        print(" Test-set evaluation")
        print("=" * 60)
        for k, v in metrics.items():
            print(f"    {k:<22} {v:.6f}")
        print("=" * 60)
    

    def run(self):
        """
        Pipeline: train -> load best checkpoint -> evaluate -> log
        """

        model, train_loss_history, epoch_history, sigma_history= self.train()

        cfg= self.cfg
        n= cfg["n_numbers"]
        spt= cfg.get("samples_per_train", cfg.get("samples_per_num_train", 5))
        ckpt_name= f"{n}_{spt}_best_state_dict.pkl"
        ckpt_path= os.path.join(BML.trained_model_path, ckpt_name)

        best_model= BML.Direct_Permutation(cfg)
        if os.path.exists(ckpt_path):
            best_model.perm_encoder.load_state_dict(
                torch.load(ckpt_path, map_location="cpu")
            )
            print(f"\nLoaded best checkpoint: {ckpt_path}")
        else:
            print(f"\n[Warning] Checkpoint not found at {ckpt_path}."
                  "Using last model state for evaluation.")
            best_model= model
        
        metrics= self.evaluate(best_model)

        self.log_test_results(metrics, sigma_history)
        self.print_metrics(metrics)

        return {
            "model": best_model,
            "train_loss_history": train_loss_history, 
            "epoch_history":epoch_history,
            "sigma_history":sigma_history,
            "test_metrics":metrics,
        }