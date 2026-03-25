#!/bin/bash

echo "Select an option to run test.py:"
echo "1) Run with config file"
echo "2) Run with checkpoint"
echo "3) Run with specific test set size"
echo "4) Run with verbose output"
echo "5) Exit"

read -p "Enter choice [1-5]: " choice

case $choice in
  1)
    python test.py --config my_config.yaml
    ;;
  2)
    python test.py --checkpoint path/to/model.pkl
    ;;
  3)
    python test.py --test_set_size 50
    ;;
  4)
    python test.py --verbose
    ;;
  5)
    echo "Exiting..."
    ;;
  *)
    echo "Invalid choice!"
    ;;
esac

# to make it executable::
# chmod +x test.sh

# to run it
# ./scripts/test.sh

