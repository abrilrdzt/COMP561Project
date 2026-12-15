How to run
Open a terminal in ToSubmit and run these commands in order.
python3 -m pip install numpy pandas scipy
python3 make_dataset.py
python3 model.py
python3 make_datasets2.py
python3 run_noise_tests.py
- make_dataset.py calls generate_data.py to create three datasets with a noise standard deviation of 0.22 pA.
- model.py predicts the receptor states for each dataset.
- make_datasets2.py adds recordings with noise levels of 0.44 and 0.66 pA.
- run_noise_tests.py compares predictions at 0, 0.22, 0.44 and 0.66 pA.
Each test run creates a new noise_tests_* folder. Open comparison.csv for overall accuracy and state_recall.csv for recall by state.