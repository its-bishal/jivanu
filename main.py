
import argparse
import sys
import os
import torch

from pipeline import BMLPipeline, load_config
from models.BML import BML, BML_ops

# Arguement Parsing-----------------------------------
def parse_args(argv=None):
    parser= argparse.ArgumentParser(
        description= "BML: Bipartite Matching Learning pipeline"
    )
    parser.add_argument(
        "--config",
        type= str,
        default= "pipeline.yaml",
        help= "Path to the YAML configuration file (default: pipeline.yaml)",
    )
    parser.add_argument(
        "--mode",
        type= str,
        choices= ["train", "eval", "train_eval"],
        default= "train_eval",
        help= "Pipeline mode: train | eval | train_eval ( default: train_eval)",
    )
    parser.add_argument(
        "--checkpoint",
        type= str,
        default= None,
        help= "Path to a model checkpoint .pkl file (used only in eval mode)",
    )
    return parser.parse_args(argv)

# Mode handler--------------------------------------
def run_train(pipeline: BMLPipeline):
    """Train model and save the best checkpoint"""
    model, train_loss_history, epoch_history, sigma_history= pipeline.train()
    print(f"\nTraining finished. Best loss: {min(train_loss_history):.7f}")
    return model, sigma_history


def run_eval(pipeline: BMLPipeline, checkpoint:str | None = None):
    """
    Evaluate a saved model checkpoint.
    If no checkpoint is provided the function looks for the default one derivedd from the config.
    """
    cfg= pipeline.cfg
    n= cfg["n_numbers"]
    spt= cfg.get("samples_per_train", cfg.get("samples_per_num_train", 5))

    if checkpoint is None:
        checkpoint= os.path.join(
            BML.trained_model_path,
            f"{n}_{spt}_best_state_dict.pkl",
        )
    if not os.path.exists(checkpoint):
        print(f"[Error] Checkpoint not found: {checkpoint}")
        sys.exit(1)
    
    eval_model= BML.Direct_Permutation(cfg)
    eval_model.perm_encoder.load_state_dict(
        torch.load(checkpoint, map_location="cpu")
    )
    print(f"Loaded checkpoint: {checkpoint}")

    metrics= pipeline.evaluate(eval_model)
    pipeline.print_metrics(metrics)
    return metrics

def run_train_eval(pipeline: BMLPipeline):
    """Full pipeline: train -> evaluate -> log"""
    return pipeline.run()

# Entry point-----------------------------------------------
def main(argv=None):
    args= parse_args(argv)

    if not os.path.exists(args.config):
        print(f"[Error] config file not found: {args.config}")
        sys.exist(1)
    
    cfg= load_config(args.config)
    print(f"loaded config :{args.config}")
    print(f"Device :{'cuda' if torch.cuda.is_available() else 'cpu'}")
    print(f"n_numbers :{cfg['n_numbers']}")
    print(f"mode :{args.mode}\n")

    pl= BMLPipeline(cfg)

    if args.mode == "train":
        run_train(pl)
    elif args.mode == "eval":
        run_eval(pl, checkpoint=args.checkpoint)
    else:
        results= run_train_eval(pl)
        print("\nPipeline complete.")
        return results

if __name__ == "__main__":
    main()

