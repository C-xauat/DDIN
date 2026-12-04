# DDIN
This repository provides the source code, processed datasets, trained model checkpoints, and supplementary data for the study:
Inference of Earthquake Induced Damage Distributions in Reinforced Concrete Frames from Sparse Observations: A Graph Neural Network Approach
The study proposes a Damage Distribution Inference Network (DDIN), a heterogeneous graph neural network for inferring unobserved damage states of reinforced concrete (RC) frame components from sparse damage observations, structural information, and seismic intensity measures.
The repository is intended to facilitate the reproduction of the numerical experiments, model comparisons, ablation studies, and structural response analyses presented in the manuscript.

2. Description of the Repository Contents

2.1 DDIN Model and Masking Strategies

• DDIN.py: Main implementation of the proposed Damage Distribution Inference Network.​
• processed/: Contains processed graph datasets and trained model checkpoints for the masking strategies investigated in this study.​
The main contents are organized as follows:​
• processed/MS-1/, processed/MS-2/, and processed/MS-3/: Processed training, validation, and test datasets, together with the corresponding trained model checkpoints.​
• processed/MS-4-MS-6/: Scripts, datasets, and experimental results associated with MS-4 to MS-6. This directory includes the structure-wise data split, multi-mask datasets, and unified DDIN evaluation results.​
The unified results include model checkpoints, training histories, training curves, and confusion matrices for five random seeds (17, 42, 123, 2025, and 3407).​

2.2 Baseline Models

The performance comparison/ directory contains the implementations and datasets for two baseline models:​
• GCN/: Graph Convolutional Network, implemented in GCN.py, together with the processed datasets and trained model checkpoints.​
• HGCN/: Heterogeneous Graph Convolutional Network, implemented in HGCN.py, together with the processed datasets and trained model checkpoints.​
The trained checkpoints are stored in the corresponding model directories.​

2.3 Hyperparameter Ablation Study

The ablation study/ directory contains the MS-2 processed dataset and the Python script used for hyperparameter selection and ablation experiments.​
The main script is:​
• Hyperparameter_selection.py​
The directory processed_dataset (MS-2)/ contains the processed graph data, experimental results, model checkpoints, confusion matrices, and learning curves associated with the ablation experiments.​

2.4 Ground-Motion Records

The selected ground-motion records/ directory contains 21 selected unscaled ground-motion records obtained from the PEER NGA database.​
The records are organized into individual folders (PEERNGARecords_Unscaled1 to PEERNGARecords_Unscaled21). The folders contain the corresponding ground-motion files, including acceleration, velocity, and displacement records where available, together with the associated search-result files.​

2.5 Structural Damage State Inference and Response Analysis

The structural responses/ directory contains the data and scripts for DDIN-based damage inference and subsequent structural response analysis.​
The main files include:​
• target_graphs_raw.pt: Raw heterogeneous graph data for the nine target structural cases.​
• target_graphs_ms2.pt: Graph data after applying the MS-2 masking strategy to simulate sparse damage observations.​
• best_model_seed_17.pth, best_model_seed_42.pth, best_model_seed_123.pth, best_model_seed_2025.pth, and best_model_seed_3407.pth: Five pretrained DDIN models corresponding to different random seeds.​
• feature_stats.pt: Feature normalization statistics calculated during model training.​
• predict_nine_cases.py: Script for loading the pretrained models and performing damage state inference for the nine target cases.​
The prediction_results/ directory contains the case-level evaluation results, node-level predictions, and prediction probabilities for individual graphs.​
The processed_dataset_targeted_holdout/ directory contains the datasets used for the targeted holdout evaluation, including the training, validation, and test datasets, as well as the excluded target samples.​
The subdirectories S1/, S2/, and S3/ contain the corresponding damaged finite-element models, damage indices, OpenSees executable, and structural response results. The response outputs are organized under their respective result/ directories.​

2.6 Label Perturbation

The label perturbation/ directory contains the implementation and datasets for evaluating the robustness of DDIN to errors in observed damage labels.​
The experiments introduce misclassification rates of 5%, 10%, and 20% into the observed damage labels. Only the damage-label input features of observed nodes are perturbed, while the ground-truth labels and hidden-node masks remain unchanged. Perturbations are restricted to adjacent damage states.​
Five independently trained DDIN models, corresponding to random seeds 17, 42, 123, 2025, and 3407, are evaluated. For each error rate, five independent perturbation repetitions are conducted for each model. Model performance is evaluated on hidden nodes using Accuracy, Macro-F1, and Balanced Accuracy.​
The directory includes the experimental script, MS-2 training, validation, and test datasets, and the corresponding five trained model checkpoints.​

2.7 Additional Input Feature: Sa(T1)

The input feature Sa/ directory contains the scripts, datasets, and experimental results associated with incorporating spectral acceleration at the fundamental period, Sa(T1), as an additional input feature.​
The main scripts are:​
• DDIN_Sa.py: Implementation of the additional input feature experiments.​
• MS-4-MS-6/DDIN_Sa_MS-4.py: Implementation of the corresponding experiments for the MS-4 to MS-6 data organization.​
These experiments investigate whether combining PGA with Sa(T1) improves the damage-state inference performance of DDIN compared with using PGA alone.​
The directory also contains processed datasets, trained model checkpoints, evaluation results, and confusion matrices for the corresponding experiments.​

2.8 Structure-wise Data Split

The structure_wise_split/ directory contains datasets and experimental results for evaluating DDIN using structure-wise data separation.​
Unlike the sample-wise splitting strategy adopted in the main experiments, structure-wise splitting assigns all samples belonging to the same structural prototype to a single subset. This evaluation is designed to assess the generalization capability of DDIN to previously unseen structural prototypes.​
The current directory contains experimental results for MS-1 and MS-4 to MS-5, including:​
• Training, validation, and test datasets.​
• Trained model checkpoints for five random seeds.​
• Five-seed evaluation results and confusion matrices.​
• Training curves and error-analysis figures.​
• Structure-wise split metadata and mask configuration information.​
Additional structure-wise datasets and unified evaluation results for MS-4 to MS-6 are organized under:​
processed/MS-4-MS-6/structure_split_unmasked/​
This directory includes split metadata, split summaries, unmasked graph datasets, and the corresponding multi-mask datasets and evaluation results.

3. Environment Setup

The code was developed and tested using the following software environment:
• Operating System: Windows 10
• Python: 3.12.13
• PyTorch: 2.11.0+cu128
• PyTorch Geometric: 2.7.0
• CUDA (PyTorch runtime): 12.8
• NumPy: 2.4.3
• Pandas: 3.0.2
• Scikit-learn: 1.8.0
• Matplotlib: 3.10.9
• SciPy: 1.17.1
A CUDA-enabled GPU is recommended for model training and inference. The software and hardware configurations listed above correspond to the environment used in this study.


4. Reproduction of the Main Results

4.1 Table 6 and Fig. 8: Main Experimental Results

The main DDIN experiments are implemented in:

DDIN.py

The processed datasets for the masking strategies are provided under:

processed/

To run the main implementation from the repository root:

python DDIN.py

The corresponding dataset and masking configuration should be selected according to the experiment being reproduced.

The repository provides the trained model checkpoints for five random seeds:

17, 42, 123, 2025, 3407

For MS-4 to MS-6, the corresponding implementation and unified experimental results are organized under:

processed/MS-4-MS-6/

4.2 Table A.1: Performance Comparison

Table A.1 compares the proposed DDIN with the baseline models.

The implementations and processed datasets are available in:

performance comparison/GCN/
performance comparison/HGCN/

The corresponding scripts are:

GCN.py: Graph Convolutional Network.

HGCN.py: Heterogeneous Graph Convolutional Network.

To execute the GCN implementation:

cd "performance comparison/GCN"
python GCN.py

To execute the HGCN implementation:

cd "performance comparison/HGCN"
python HGCN.py

The corresponding training, validation, and test datasets, together with the trained model checkpoints, are provided in their respective directories.

4.3 Table A.2: Hyperparameter Ablation Study

The hyperparameter ablation experiments are implemented in:

ablation study/Hyperparameter_selection.py

The corresponding MS-2 dataset is provided in:

ablation study/processed_dataset (MS-2)/

To run the experiments:

cd "ablation study"
python Hyperparameter_selection.py

The experimental outputs include the ablation result tables, model checkpoints, confusion matrices, epoch histories, and learning curves.

4.4 Table A.3: Selected Ground-Motion Records

The 21 selected unscaled ground-motion records are provided in:

selected ground-motion records/

The corresponding record files are organized into individual folders. Each folder contains the available ground-motion components and associated PEER NGA search-result information.
These records provide the ground-motion data used in the study.

4.5 Table A.5: Structural Damage State Inference and Response Analysis

The structural damage inference procedure is implemented using the files in:
structural responses/
The main inference script is:
predict_nine_cases.py
To reproduce the inference results, execute the following command from the structural responses/ directory:
python predict_nine_cases.py
The script loads the raw and masked graph data, applies the saved feature normalization statistics, and performs inference using the five pretrained DDIN models. The prediction probabilities from the five models are averaged to obtain the ensemble predictions.
The node-level predictions and case-level evaluation results are saved in:
structural responses/prediction_results/
The probability outputs for individual graphs are stored in:
structural responses/prediction_results/probabilities_by_graph/
Structural Response Analysis
The S1/, S2/, and S3/ directories contain the corresponding damaged finite-element models, damage indices, and OpenSees response outputs.
The Tcl model files are provided in their respective directories. The S1 model file is currently named model _damage.tcl, whereas the S2 and S3 model files are named model_damage.tcl.
Running the corresponding Tcl model files in OpenSees generates the structural response results, which are organized under the respective result/ directories.

4.6 Table 9 Reproduction of the Label Perturbation Experiments

The label perturbation experiments are implemented in:
label perturbation/DDIN_perturbation.py
The corresponding MS-2 dataset is provided in:
label perturbation/MS-2/
It includes:
train_data.pt
val_data.pt
test_data.pt
Five pretrained DDIN model checkpoints corresponding to the five random seeds.
To run the training and evaluation script:
cd "label perturbation"
python DDIN_perturbation.py
The script trains and evaluates DDIN under observed-label misclassification rates of 5%, 10%, and 20%, following the perturbation settings described in Section 2.6.
The experimental evaluation includes five independent perturbation repetitions for each error rate and each pretrained model. Performance is assessed using Accuracy, Macro-F1, and Balanced Accuracy on hidden nodes.

4.7 Fig. A.3 Reproduction of the Additional Input Feature Experiments

The additional input feature experiments are provided in:
input feature Sa/
The main implementation is:
DDIN_Sa.py
To run the corresponding experiments:
cd "input feature Sa"
python DDIN_Sa.py
For the MS-4 to MS-6 experiments, the corresponding implementation is:
input feature Sa/MS-4-MS-6/DDIN_Sa_MS-4.py
The experiments compare DDIN performance using PGA alone with that obtained by incorporating Sa(T1) as an additional input feature.
The processed datasets, trained model checkpoints, and evaluation results are organized according to the corresponding masking strategies.

4.8 Table 8 Reproduction of the Structure-wise Splitting Experiments

The structure-wise splitting experiments are provided in:
structure_wise_split/
For the MS-4 to MS-5 experiments, the corresponding implementation is:
structure_wise_split/MS-4-MS-5/DDIN.py
To run the script:
cd "structure_wise_split/MS-4-MS-5"
python DDIN.py
Additional datasets and implementation files for the MS-4 to MS-6 structure-wise experiments are available under:
processed/MS-4-MS-6/
The structure-wise split metadata, processed graph datasets, trained model checkpoints, and evaluation results are provided in the corresponding directories.
Unlike the main experiments, which use sample-wise splitting, these supplementary experiments assign all samples belonging to the same structural prototype to a single subset. This evaluation examines the generalization capability of DDIN when applied to structural prototypes not represented in the training data.

5. Data and Code Availability

The source code, processed datasets, trained model checkpoints, selected ground-motion records, and structural response data are provided in this repository.
Repository platform: JiHuLab (GitLab-based platform).
Repository URL: https://jihulab.com/xxxxx12138/ddin

6. Citation

If you use the code or data provided in this repository, please cite the associated publication:
